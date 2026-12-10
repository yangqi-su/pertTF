"""RIN encoder over all gene tokens of a cell (pertset stage-1 arch 'rin', after Recurrent Interface Networks).

M learned latents and the cell's gene tokens update each other in blocks:
  read     latents cross-attend to every gene token (M x G, linear in G)
  compute  self-attention layers among the latents only
  write    every gene token cross-attends to the latents; the update enters through a per-block gate
           that starts at 0, so gene tokens begin as their input embeddings
and a final read of the updated genes. Genes never attend to each other directly, so all ~26k genes of
the full panel fit in every step.

Latent options (defaults are the original encoder; existing checkpoints load unchanged):
  latent_cls      True: the CLS embedding is added to every latent. In pertTF the CLS token's embedding is the
                  same for every cell (token <cls>, value -3), so this adds one shared vector to all latents.
                  False: latents start as their own learned vectors only.
  pool            'mean': output position 0 is LayerNorm(mean of the final latents). 'attention': a learned
                  query attends over the final latents (one cross-attention block), so latents can differ in
                  how much they contribute to the cell vector and receive different gradients.
  latent_init_std standard deviation of the learned initial latents (0.02 originally; ~1.5 gives the norm of a
                  token embedding, ~24 for d = 256).

The attribute recompute (a training setting, not saved with the model; train.py sets it) selects which
blocks' gene-sized activations are recomputed in the backward pass instead of stored: 'reads_writes'
(all; the default), 'writes' (read activations stored) or 'none'.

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
        mask = None if key_padding is None else ~key_padding[:, None, None, :]
        attended = attend(q, k, v, mask, self.dropout if self.training else 0.0)
        x = x + self.out(attended.reshape(B, Lq, D))
        return x + self.mlp(self.norm_mlp(x))


class RINEncoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, n_latents: int = 256, n_blocks: int = 3,
                 latent_layers: int = 2, dropout: float = 0.0, latent_cls: bool = True, pool: str = 'mean',
                 latent_init_std: float = 0.02, pool_query_init_std: float = 1.0, write_gate: str = 'learned',
                 write_gate_init: float = 0.0):
        super().__init__()
        if pool not in ('mean', 'attention'):
            raise ValueError("pool must be 'mean' or 'attention'")
        if write_gate not in ('learned', 'none'):
            raise ValueError("write_gate must be 'learned' or 'none'")
        self.recompute = 'reads_writes'
        self.latent_cls = latent_cls
        self.pool_type = pool
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * latent_init_std)
        self.reads = nn.ModuleList(CrossBlock(d_model, nhead, dropout=dropout) for _ in range(n_blocks + 1))
        self.computes = nn.ModuleList(
            nn.ModuleList(CrossBlock(d_model, nhead, dropout=dropout, cross=False) for _ in range(latent_layers))
            for _ in range(n_blocks))
        self.writes = nn.ModuleList(CrossBlock(d_model, nhead, mlp_ratio=1, dropout=dropout) for _ in range(n_blocks))
        # 'learned': genes + gate * (write - genes), one scalar per block, starting at write_gate_init (0: the
        # write-back starts closed); 'none': the write block's own residual, as in the original RIN
        self.write_gate = nn.Parameter(torch.full((n_blocks,), float(write_gate_init))) if write_gate == 'learned' else None
        self.norm_cell = nn.LayerNorm(d_model)
        self.norm_genes = nn.LayerNorm(d_model)
        if pool == 'attention':
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * pool_query_init_std)
            self.pool = CrossBlock(d_model, nhead, dropout=dropout)

    def forward(self, src: Tensor, src_key_padding_mask: Tensor = None) -> Tensor:
        # pass a mask only when some cell is padded, so unpadded batches use the flash kernels; decided once
        # here, outside encode (the part train.py compiles), so the compiled graph has no data-dependent branch
        if src_key_padding_mask is None or not src_key_padding_mask[:, 1:].any():
            return self.encode(src, None)
        return self.encode(src, src_key_padding_mask[:, 1:])

    def encode(self, src: Tensor, padding: Tensor = None) -> Tensor:
        cls, genes = src[:, :1], src[:, 1:]
        z = self.latents.unsqueeze(0).expand(len(src), -1, -1)                     # (B, M, d)
        if self.latent_cls:
            z = z + cls
        for block, (read, write) in enumerate(zip(self.reads, self.writes)):
            z = self.run(read, self.recompute == 'reads_writes', z, genes, padding)
            for layer in self.computes[block]:
                z = layer(z)
            written = self.run(write, self.recompute != 'none', genes, z)
            genes = written if self.write_gate is None else genes + self.write_gate[block] * (written - genes)
        z = self.run(self.reads[-1], self.recompute == 'reads_writes', z, genes, padding)
        if self.pool_type == 'attention':
            cell = self.pool(self.pool_query.expand(len(z), -1, -1), z)                 # (B, 1, d)
        else:
            cell = z.mean(1, keepdim=True)
        return torch.cat([self.norm_cell(cell), self.norm_genes(genes)], dim=1)

    def run(self, block, recompute, *args):
        # In training, gene-sized activations of the selected blocks are recomputed in the backward pass
        # instead of stored: all stored, they peaked at 140 GB for 128 cells x 26k genes (H200 smoke run).
        if recompute and self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)
