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

state_query=True (RIN): each output gene's query also gets a projection of that gene's encoder state
in this cell (q_g = W(sigmoid(gene2query(emb_g) + P h_g))), so the change profile is no longer confined
to the span of fixed gene queries. P starts at zero; the knockout still enters only through v, so WT
keeps an exactly zero response.

gene_mlp=True (RIN): a direct per-gene term added to the change, from each gene's encoder state and
the knockout: gate(e) * MLP(h_g + K e). The MLP output layer starts at zero; gate is linear in e
without bias, so WT keeps an exactly zero response.

gene_mlp_stats=True (needs gene_mlp and query_stats): the gene MLP's input also gets an MLP of the gene's
statistics in the source context (the query_stats table): gate(e) * MLP(h_g + K e + S(stats_cg)). S's output
layer starts at zero, so a fresh model begins as the head without it.

lowrank=False (ablation, needs gene_mlp): the low-rank term q_g . v is left out and the change is the gene
MLP's alone. Its modules are still built (so the state dict keeps its keys) but unused.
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


def states_for_genes(tokens, token_gene_ids, token_padding, gene_ids):
    """Encoder states (B, L, d) of the read genes, rearranged to the output genes (B, G) in output order;
    zero for output genes the encoder did not read (e.g. outside the panel with the read_panel input)."""
    unread = gene_ids.max() + 1
    read_ids = token_gene_ids.masked_fill(token_padding, unread)
    sorted_ids, order = read_ids.sort(dim=1)
    position = torch.searchsorted(sorted_ids, gene_ids).clamp_max(sorted_ids.shape[1] - 1)
    found = sorted_ids.gather(1, position) == gene_ids
    index = order.gather(1, position)
    states = tokens.gather(1, index.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
    return states * found.unsqueeze(-1).to(states.dtype)


class GroupDeltaDecoder(nn.Module):
    def __init__(self, model, rank: int, context: str = 'cls', latents: int = 16, heads: int = 4,
                 query_stats: bool = False, state_query: bool = False, gene_mlp: bool = False,
                 gene_mlp_stats: bool = False, lowrank: bool = True):
        super().__init__()
        if gene_mlp_stats and not (gene_mlp and query_stats):
            raise ValueError('gene_mlp_stats feeds the query_stats table into the gene MLP: needs gene_mlp and query_stats')
        if not lowrank and not gene_mlp:
            raise ValueError('lowrank=False leaves only the gene MLP: needs gene_mlp')
        if context not in CONTEXTS:
            raise ValueError(f'delta context must be one of {CONTEXTS}')
        pert_dim = model.d_model if model.pert_dim is None else model.pert_dim
        d_model = model.d_model
        self.context = context
        self.query_stats = query_stats
        self.state_query = state_query
        self.gene_mlp_enabled = gene_mlp
        self.gene_mlp_stats = gene_mlp_stats
        self.lowrank = lowrank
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
        if state_query:
            self.state_query_projection = nn.Linear(d_model, self.gene2query.out_features)
            nn.init.zeros_(self.state_query_projection.weight)
            nn.init.zeros_(self.state_query_projection.bias)
        if gene_mlp:
            self.gene_mlp_ko = nn.Linear(pert_dim, d_model, bias=False)
            self.gene_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            self.gene_mlp_gate = nn.Linear(pert_dim, 1, bias=False)
            nn.init.zeros_(self.gene_mlp[-1].weight)
            nn.init.zeros_(self.gene_mlp[-1].bias)
        if gene_mlp_stats:
            self.stats_to_state = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            nn.init.zeros_(self.stats_to_state[-1].weight)
            nn.init.zeros_(self.stats_to_state[-1].bias)

    def forward(self, z: Tensor, e: Tensor, genes: Tensor, source: Tensor,
                tokens: Tensor = None, token_padding: Tensor = None,
                gene_ids: Tensor = None, context_ids: Tensor = None, token_gene_ids: Tensor = None,
                latents: Tensor = None) -> dict:
        """z (B, d) CLS; e (B, p) knockout features; genes (1, G, d) embeddings of the output genes, which
        every cell shares; source (B, G) control log1p; tokens (B, L, d) encoder outputs of the read genes
        (no CLS); token_padding (B, L) True at padded positions; gene_ids (B, G) vocabulary ids of the
        output genes; context_ids (B,) source-cell context indices, read only with query_stats;
        token_gene_ids (B, L) vocabulary ids of the read genes; latents (B, M, d) RIN's final latents."""
        # Every cell decodes the same output genes, so the gene queries are computed once per batch (once per
        # source context with query_stats): query (U, G, d), U = 1 without query_stats; cell b uses row
        # cell_context[b]. A (B, G, d) copy per cell would hold identical rows.
        if not (gene_ids == gene_ids[:1]).all():
            raise ValueError('the group-delta head expects the same output genes in every cell')
        query_input = self.gene2query(genes)                                      # (1, G, d)
        cell_context = torch.zeros(len(z), dtype=torch.long, device=z.device)
        if self.query_stats:
            batch_contexts, cell_context = context_ids.unique(return_inverse=True)
            stats_context = cell_context      # row of `stats` for each cell (state_query re-indexes cell_context per cell)
            stats = self.context_stats[batch_contexts][:, gene_ids[0]]                    # (U, G, 2)
            query_input = query_input + self.stats_mlp(stats)
        if self.state_query:
            # each cell's gene states shift its own queries, so the queries become per cell: (B, G, d)
            query_input = query_input[cell_context] + self.state_query_projection(
                states_for_genes(tokens, token_gene_ids, token_padding, gene_ids))
            cell_context = torch.arange(len(z), device=z.device)
        query = self.W(torch.sigmoid(query_input))                    # (U, G, d); (B, G, d) with state_query

        def expression(vector):
            """(B, d) -> (B, G) float32: each cell's vector against its own gene queries"""
            if self.state_query:
                return torch.bmm(query, vector.unsqueeze(2)).squeeze(2).float()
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
        if self.lowrank:
            shared_expression = expression(shared)
            adjustment_expression = expression(adjustment)
        else:
            shared_expression = torch.zeros_like(source, dtype=torch.float32)
            adjustment_expression = torch.zeros_like(source, dtype=torch.float32)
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
        if self.gene_mlp_enabled:
            states = states_for_genes(tokens, token_gene_ids, token_padding, gene_ids)
            mlp_input = states + self.gene_mlp_ko(e).unsqueeze(1)
            if self.gene_mlp_stats:
                # each gene's statistics in the cell's source context: (U, G, d) rows picked per cell
                mlp_input = mlp_input + self.stats_to_state(stats)[stats_context]
            direct = self.gene_mlp(mlp_input).squeeze(-1) * self.gene_mlp_gate(e)
            adjustment_expression = adjustment_expression + direct.float()
        raw = source.float() + shared_expression + adjustment_expression
        return dict(delta_prediction=raw.clamp_min(0), shared_expression=shared_expression,
                    adjustment_expression=adjustment_expression, negative_fraction=(raw < 0).float().mean())
