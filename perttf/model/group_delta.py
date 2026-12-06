"""Observed-control log1p response head, separate from source reconstruction.

context selects what the head reads about the source cell:
  'cls'      the CLS vector only (original head; old checkpoints load unchanged)
  'ko_pool'  CLS plus a knockout-conditioned attention pool over the encoder's gene tokens,
             entering the cell x knockout adjustment term
  'latents'  the 'cls' head plus K latent vectors (learned queries shifted by the knockout) that
             attend over the gene tokens; each output gene attends over the K latents
New modules start with zero output weights, so a fresh model begins as the 'cls' head, and every
added path is multiplied by a projection of the knockout embedding, so WT (zero features) keeps
an exactly zero response.

query_stats=True adds, to every output gene's query, an MLP of that gene's statistics in the source
cell's context (mean log1p and fraction nonzero over the context's WT cells; pertset decoder option C1).
The table is a buffer indexed (context, vocabulary gene): the training script fills it from the WT cells it
trains on, and prediction overwrites a context's row from that context's source cells. The MLP's output
layer starts at zero, so a fresh model begins as the head without statistics.
"""
import copy

import numpy as np
import torch
from scipy import sparse
from torch import nn, Tensor

CONTEXTS = ('cls', 'ko_pool', 'latents')


def gene_stats(x):
    """(cells, genes) log1p expression -> (genes, 2) float32: mean and fraction of cells nonzero."""
    if sparse.issparse(x):
        nonzero = x.getnnz(axis=0) / x.shape[0]
    else:
        nonzero = (np.asarray(x) > 0).mean(0)
    mean = np.asarray(x.mean(0)).ravel()
    return torch.tensor(np.stack([mean, nonzero], 1), dtype=torch.float32)


class GroupDeltaDecoder(nn.Module):
    def __init__(self, model, rank: int, context: str = 'cls', latents: int = 16, heads: int = 4,
                 query_stats: bool = False):
        super().__init__()
        if context not in CONTEXTS:
            raise ValueError(f'delta context must be one of {CONTEXTS}')
        pert_dim = model.d_model if model.pert_dim is None else model.pert_dim
        d_model = model.d_model
        self.context = context
        self.query_stats = query_stats
        self.shared = nn.Linear(pert_dim, d_model, bias=False)
        self.cell_projection = nn.Linear(d_model, rank)
        self.pert_projection = nn.Linear(pert_dim, rank, bias=False)
        self.adjustment = nn.Linear(rank, d_model, bias=False)
        self.gene2query = copy.deepcopy(model.mvc_decoder.gene2query)
        self.W = copy.deepcopy(model.mvc_decoder.W)
        nn.init.zeros_(self.shared.weight)
        nn.init.zeros_(self.adjustment.weight)
        if context == 'ko_pool':
            self.ko_query = nn.Linear(pert_dim, d_model, bias=False)
            self.token_pool = nn.MultiheadAttention(d_model, heads, batch_first=True)
            self.pooled_projection = nn.Linear(d_model, rank, bias=False)
            nn.init.zeros_(self.pooled_projection.weight)
        elif context == 'latents':
            self.latent_queries = nn.Parameter(torch.randn(latents, d_model) * d_model ** -0.5)
            self.latent_ko = nn.Linear(pert_dim, d_model, bias=False)
            self.latent_pool = nn.MultiheadAttention(d_model, heads, batch_first=True)
            self.latent_key = nn.Linear(d_model, d_model, bias=False)
            self.latent_value = nn.Linear(d_model, d_model, bias=False)
            self.latent_gate = nn.Linear(pert_dim, d_model, bias=False)
            nn.init.zeros_(self.latent_value.weight)
        if query_stats:
            self.register_buffer('context_stats', torch.zeros(model.n_cls, model.vocab_size, 2))
            self.stats_mlp = nn.Sequential(nn.Linear(2, d_model), nn.GELU(),
                                           nn.Linear(d_model, self.gene2query.out_features))
            nn.init.zeros_(self.stats_mlp[-1].weight)
            nn.init.zeros_(self.stats_mlp[-1].bias)

    def forward(self, z: Tensor, e: Tensor, genes: Tensor, source: Tensor,
                tokens: Tensor = None, token_padding: Tensor = None,
                gene_ids: Tensor = None, context_ids: Tensor = None) -> dict:
        """z (B, d) CLS; e (B, p) knockout features; genes (1, G, d) embeddings of the output genes, which
        every cell shares; source (B, G) control log1p; tokens (B, L, d) encoder outputs of the read genes
        (no CLS); token_padding (B, L) True at padded positions; gene_ids (B, G) vocabulary ids of the
        output genes; context_ids (B,) source-cell context indices, read only with query_stats."""
        # Every cell decodes the same output genes, so the gene queries are computed once per batch (once per
        # source context with query_stats): query (U, G, d), U = 1 without query_stats; cell b uses row
        # cell_context[b]. A (B, G, d) copy per cell would hold identical rows.
        if not (gene_ids == gene_ids[:1]).all():
            raise ValueError('the group-delta head expects the same output genes in every cell')
        query_input = self.gene2query(genes)                                      # (1, G, d)
        cell_context = torch.zeros(len(z), dtype=torch.long, device=z.device)
        if self.query_stats:
            batch_contexts, cell_context = context_ids.unique(return_inverse=True)
            stats = self.context_stats[batch_contexts][:, gene_ids[0]]                    # (U, G, 2)
            query_input = query_input + self.stats_mlp(stats)
        query = self.W(torch.sigmoid(query_input))                                 # (U, G, d)

        def expression(vector):
            """(B, d) -> (B, G) float32: each cell's vector against its own context's gene queries"""
            scores = torch.einsum('ugd,bd->ubg', query, vector)                            # (U, B, G)
            return scores[cell_context, torch.arange(len(vector), device=vector.device)].float()

        if self.context != 'cls':
            # Padded encoder outputs are not guaranteed finite; attention weights of 0 would not remove NaN.
            tokens = tokens.masked_fill(token_padding.unsqueeze(-1), 0)
        cell = self.cell_projection(z)
        if self.context == 'ko_pool':
            pooled, _ = self.token_pool(self.ko_query(e).unsqueeze(1), tokens, tokens,
                                        key_padding_mask=token_padding, need_weights=False)
            cell = cell + self.pooled_projection(pooled.squeeze(1))
        shared = self.shared(e)
        adjustment = self.adjustment(torch.tanh(cell) * self.pert_projection(e))
        shared_expression = expression(shared)
        adjustment_expression = expression(adjustment)
        if self.context == 'latents':
            query = query[cell_context]                                                # (B, G, d)
            latent_queries = self.latent_queries.unsqueeze(0) + self.latent_ko(e).unsqueeze(1)   # (B, K, d)
            latent, _ = self.latent_pool(latent_queries, tokens, tokens,
                                         key_padding_mask=token_padding, need_weights=False)
            # gene g attends over the K latents; its change is sum_k a_gk * (query_g . u_k), with
            # u_k = value(latent_k) * gate(e); computed without a (B, G, d) intermediate
            attention = torch.softmax(torch.bmm(query, self.latent_key(latent).transpose(1, 2))
                                      / query.shape[-1] ** 0.5, dim=-1)                  # (B, G, K)
            u = self.latent_value(latent) * self.latent_gate(e).unsqueeze(1)             # (B, K, d)
            latent_expression = (attention * torch.bmm(query, u.transpose(1, 2))).sum(-1).float()
            adjustment_expression = adjustment_expression + latent_expression
        raw = source.float() + shared_expression + adjustment_expression
        return dict(delta_prediction=raw.clamp_min(0), shared_expression=shared_expression,
                    adjustment_expression=adjustment_expression, negative_fraction=(raw < 0).float().mean())
