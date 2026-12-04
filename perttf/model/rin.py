"""RIN encoder over all gene tokens of a cell (pertset stage-1 arch 'rin', after Recurrent Interface Networks).

M learned latents and the cell's gene tokens update each other in blocks:
  read     latents cross-attend to every gene token (M x G, linear in G)
  compute  self-attention layers among the latents only
  write    every gene token cross-attends to the latents; the update enters through a per-block gate
           that starts at 0, so gene tokens begin as their input embeddings
and a final read of the updated genes. Genes never attend to each other directly, so all ~26k genes of
the full panel fit in every step.

Drop-in for pertTF's transformer_encoder: takes the (B, 1 + G, d) token embeddings with the CLS token
first and returns (B, 1 + G, d). The CLS embedding (which carries what pertTF adds to every token) is
added to every latent; output position 0 is the normalised mean of the final latents (the cell vector
read by the CLS-based heads), positions 1.. are the normalised final gene states.
"""
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

# Attention kernel of every RIN block. "sdpa": PyTorch chooses; "sdpa_flash" / "sdpa_cudnn" / "sdpa_efficient":
# that PyTorch kernel forced; "flash3": FlashAttention-3 (flash_attn_interface, Hopper only, half precision).
# Calls with padded keys always use PyTorch's own SDPA choice with the mask (the flash kernels take no mask).
ATTENTION_BACKEND = 'sdpa_flash'   # fastest with attention dropout on an H200 (h1r2/fullgene/smoke/profile_rin_*.py)
SDPA_KERNELS = {'sdpa_flash': SDPBackend.FLASH_ATTENTION, 'sdpa_cudnn': SDPBackend.CUDNN_ATTENTION,
                'sdpa_efficient': SDPBackend.EFFICIENT_ATTENTION}


def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dropout: float) -> Tensor:
    """q (B, Lq, H, dh), k and v (B, Lk, H, dh); mask (B, 1, 1, Lk) True = attend, or None. Returns (B, Lq, H, dh)."""
    if ATTENTION_BACKEND == 'flash3' and mask is None:
        from flash_attn_interface import flash_attn_func
        if dropout > 0:
            raise ValueError('flash3 has no attention dropout; build the RIN encoder with dropout=0')
        out = flash_attn_func(q, k, v)
        return out[0] if isinstance(out, tuple) else out
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if ATTENTION_BACKEND in SDPA_KERNELS and mask is None:
        with sdpa_kernel(SDPA_KERNELS[ATTENTION_BACKEND]):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
    return out.transpose(1, 2)


class CrossBlock(nn.Module):
    """Pre-norm attention block: queries attend to `context` (cross=True) or to themselves, then an MLP."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4, dropout: float = 0.0, cross: bool = True):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm_query = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim) if cross else None
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x: Tensor, context: Tensor = None, key_padding: Tensor = None) -> Tensor:
        """x (B, Lq, d); context (B, Lk, d); key_padding (B, Lk) True at padded keys."""
        h = self.norm_query(x)
        c = h if context is None else self.norm_context(context)
        B, Lq, D = h.shape
        q = self.query(h).view(B, Lq, self.heads, D // self.heads)
        k, v = self.key_value(c).view(B, c.shape[1], 2, self.heads, D // self.heads).unbind(2)
        # mask only when there is padding, so unpadded calls can use the flash kernels
        mask = None if key_padding is None or not key_padding.any() else ~key_padding[:, None, None, :]
        attended = attend(q, k, v, mask, self.dropout if self.training else 0.0)
        x = x + self.out(attended.reshape(B, Lq, D))
        return x + self.mlp(self.norm_mlp(x))


class RINEncoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, n_latents: int = 256, n_blocks: int = 3,
                 latent_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)
        self.reads = nn.ModuleList(CrossBlock(d_model, nhead, dropout=dropout) for _ in range(n_blocks + 1))
        self.computes = nn.ModuleList(
            nn.ModuleList(CrossBlock(d_model, nhead, dropout=dropout, cross=False) for _ in range(latent_layers))
            for _ in range(n_blocks))
        self.writes = nn.ModuleList(CrossBlock(d_model, nhead, mlp_ratio=1, dropout=dropout) for _ in range(n_blocks))
        self.write_gate = nn.Parameter(torch.zeros(n_blocks))
        self.norm_cell = nn.LayerNorm(d_model)
        self.norm_genes = nn.LayerNorm(d_model)

    def forward(self, src: Tensor, src_key_padding_mask: Tensor = None) -> Tensor:
        cls, genes = src[:, :1], src[:, 1:]
        padding = None if src_key_padding_mask is None else src_key_padding_mask[:, 1:]
        z = self.latents.unsqueeze(0) + cls                                        # (B, M, d)
        for block, (read, write) in enumerate(zip(self.reads, self.writes)):
            z = self.run(read, z, genes, padding)
            for layer in self.computes[block]:
                z = layer(z)
            genes = genes + self.write_gate[block] * (self.run(write, genes, z) - genes)
        z = self.run(self.reads[-1], z, genes, padding)
        return torch.cat([self.norm_cell(z.mean(1, keepdim=True)), self.norm_genes(genes)], dim=1)

    def run(self, block, *args):
        # In training, the gene-sized activations of reads and writes are recomputed in the backward pass
        # instead of stored: stored, they peaked at 140 GB for 128 cells x 26k genes (H200 smoke run).
        if self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)
