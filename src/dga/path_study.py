"""Development-only alternatives for ranking genes from current support graphs."""

import torch
from torch import nn
from torch.nn import functional as F


def seed_state(graph, queries):
    queries = torch.as_tensor(queries, device=graph.node_context.device, dtype=torch.long)
    state = graph.node_context.new_zeros(graph.nd + graph.ng, len(queries))
    state[queries, torch.arange(len(queries), device=queries.device)] = 1
    return state


class PathNetwork(nn.Module):
    """NBFNet-inspired indicator, typed messages and learned sum aggregation.

    Each source type sends eight channels. Destination-specific aggregation
    distinguishes DD, DG, GD and GG while using one sparse product per hop.
    """

    def __init__(self):
        super().__init__()
        self.indicator = nn.Parameter(torch.randn(16) * 0.25)
        self.messages = nn.ModuleList(nn.Linear(16, 8, bias=False) for _ in range(2))
        self.aggregate = nn.ModuleList(nn.Linear(16, 16, bias=False) for _ in range(2))
        self.readout = nn.Linear(16, 1, bias=False)
        self.stop_logits = nn.Parameter(torch.tensor([0.0, 2.0, 0.0]))

    def forward(self, graph, queries):
        boundary = seed_state(graph, queries)[..., None] * self.indicator
        state = boundary
        outputs = []
        for hop in range(4):
            disease = self.messages[0](state[: graph.nd])
            gene = self.messages[1](state[graph.nd :])
            messages = torch.cat((F.pad(disease, (0, 8)), F.pad(gene, (8, 0))))
            incoming = torch.sparse.mm(graph.backward, messages.flatten(1)).reshape_as(state)
            update = torch.cat(
                (
                    self.aggregate[0](incoming[: graph.nd]),
                    self.aggregate[1](incoming[graph.nd :]),
                )
            )
            state = boundary + F.leaky_relu(update, negative_slope=0.1)
            if hop >= 1:
                outputs.append(self.readout(state[graph.nd :]).squeeze(-1).T)
        scores = torch.stack(outputs, -1) @ self.stop_logits.softmax(0)
        # Preserve ordering without saturating the gradient on high-mass paths.
        return torch.asinh(scores * (graph.nd + graph.ng)).exp()


def pair_features(graph, queries):
    """Two-hop counts and weighted mass, grouped by intermediate node type."""
    state = seed_state(graph, queries)
    adjacency = graph.backward
    binary = torch.sparse_coo_tensor(
        adjacency.indices(), torch.ones_like(adjacency.values()), adjacency.shape
    ).coalesce()
    features = []
    for matrix in (binary, adjacency):
        first = torch.sparse.mm(matrix, state)
        middle = torch.stack((first, first), dim=-1)
        middle[: graph.nd, :, 1] = 0
        middle[graph.nd :, :, 0] = 0
        second = torch.sparse.mm(matrix, middle.flatten(1)).reshape_as(middle)
        features.append(second[graph.nd :].transpose(0, 1))
    return torch.cat((features[0].log1p(), (features[1] * graph.ng).log1p()), dim=-1)


class PairScorer(nn.Module):
    """Learn a candidate-specific correction from typed common neighbors."""

    def __init__(self, cet):
        super().__init__()
        self.cet = cet
        self.correction = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, graph, queries):
        mass = self.cet(graph, queries)
        correction = self.correction(pair_features(graph, queries)).squeeze(-1)
        return mass * correction.clamp(-8, 8).exp()


def ranking_loss(logits, known, labels, pairwise=False):
    """Use hidden positives and the highest-ranked eligible unlabelled candidates."""
    eligible = logits.masked_fill(known, -torch.inf)
    targets = labels / labels.sum(1, keepdim=True).clamp_min(1)
    ce = -(targets * eligible.log_softmax(1).masked_fill(known, 0)).sum(1).mean()
    if not pairwise:
        return ce
    competitors = eligible.masked_fill(labels > 0, -torch.inf)
    hard = competitors.topk(min(50, logits.shape[1]), dim=1).values
    rows, columns = labels.nonzero(as_tuple=True)
    margins = hard[rows] - logits[rows, columns, None]
    counts = hard[rows].isfinite().sum(1).clamp_min(1)
    penalties = F.softplus(margins).sum(1) / counts
    return 0.5 * (ce + (penalties * targets[rows, columns]).sum() / logits.shape[0])
