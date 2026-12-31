"""Residual and relation-aware variants of conservative evidence transport."""

import torch
from torch import nn
from torch.nn import functional as F

from dga.evidence_transport import EvidenceTransport, transport_step


def relation_transport_step(graph, state, potential):
    """Use one destination potential per query and source type.

    potential[n, q, s] already encodes the destination type of node n, so its
    two source-type channels are enough to represent all four directed types.
    """
    n_nodes, n_queries, n_types = potential.shape
    source_is_gene = graph.node_context[:, 3].bool()[:, None]
    normalizers = torch.sparse.mm(graph.forward, potential.flatten(1)).reshape(
        n_nodes, n_queries, n_types
    )
    row_sum = torch.where(source_is_gene, normalizers[..., 1], normalizers[..., 0])
    scaled = state / row_sum.clamp_min(1e-12)
    routed = torch.stack(
        (scaled.masked_fill(source_is_gene, 0), scaled.masked_fill(~source_is_gene, 0)), dim=-1
    )
    incoming = torch.sparse.mm(graph.backward, routed.flatten(1)).reshape_as(potential)
    return (potential * incoming).sum(-1)


class ScaledEvidenceTransport(EvidenceTransport):
    """Keep the original walk/readout and deepen its query-conditioned potential."""

    def __init__(self, relation_aware=False, hidden=32):
        super().__init__(mode="local", hidden=hidden)
        self.relation_aware = relation_aware
        self.residual = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
        )
        if relation_aware:
            self.output = nn.Linear(hidden, 4, bias=False)
            nn.init.zeros_(self.output.weight)

    def potential(self, graph, queries, step, state):
        flow = torch.log1p((graph.nd + graph.ng) * state) / 10
        static = F.linear(graph.node_context, self.node.weight[:, :4], self.node.bias)
        hidden = static[:, None] + flow[..., None] * self.node.weight[:, 4]
        hidden = hidden + self.query(graph.query_context[queries])[None] + self.hop[step]
        hidden = hidden + self.residual(hidden)
        if self.relation_aware:
            # Each destination type gets two logits, one for each source type.
            logits = torch.cat(
                (
                    F.linear(hidden[: graph.nd], self.output.weight[:2]),
                    F.linear(hidden[graph.nd :], self.output.weight[2:]),
                )
            )
        else:
            logits = self.output(hidden).squeeze(-1)
        return logits.clamp(-8, 8).exp()

    def forward(self, graph, queries):
        queries = torch.as_tensor(queries, dtype=torch.long, device=graph.node_context.device)
        state = graph.node_context.new_zeros(graph.nd + graph.ng, len(queries))
        state[queries, torch.arange(len(queries), device=queries.device)] = 1
        propagate = relation_transport_step if self.relation_aware else transport_step
        outputs = []
        for step in range(4):
            state = propagate(graph, state, self.potential(graph, queries, step, state))
            if step >= 1:
                outputs.append(state[graph.nd :].T)
        return (torch.stack(outputs, -1) * self.stop_logits.softmax(0)).sum(-1)
