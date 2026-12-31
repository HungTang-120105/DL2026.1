"""Path Ranker with a frozen base and a gated phenotype correction."""

import torch
from torch import nn

from dga.path_ranker import PathRanker


class ReducedPathRanker(nn.Module):
    """Score candidates from the 68-channel feature layout used in the report."""

    def __init__(self):
        super().__init__()
        self.base = PathRanker(44, width=56)
        self.head = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.gate = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))

    def base_scores(self, features, known):
        # Keep graph paths, disease relations and GO. Skip protein and rank channels.
        inputs = torch.cat([features[..., :28], features[..., 34:50]], dim=-1)
        return self.base(inputs, known)[0]

    def forward(self, features, known):
        with torch.no_grad():
            scores = self.base_scores(features, known).masked_fill(known, 0)
        evidence = features[..., 64:68].float()
        state = torch.cat([scores.unsqueeze(-1), evidence], dim=-1)
        correction = self.head(evidence) * (2 * self.gate(state).sigmoid())
        return (scores + correction.squeeze(-1)).masked_fill(known, -torch.inf)
