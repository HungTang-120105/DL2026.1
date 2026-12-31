"""Independent full-candidate ranking from typed graph paths."""

import numpy as np
import torch
from torch import nn

from dga.diffusion import rownorm, tensor_sparse


def training_episode(train, seed, limit=900):
    """Sample one target per disease, with 1–3 remaining anchors, from training only."""
    rng = np.random.default_rng(seed)
    degree = train.getnnz(axis=1)
    eligible = np.flatnonzero(degree >= 2)
    queries = rng.choice(eligible, min(limit, len(eligible)), replace=False)
    support = train.copy()
    targets = []
    for disease in queries:
        start, end = train.indptr[disease : disease + 2]
        positions = rng.permutation(np.arange(start, end))
        anchors = min(len(positions) - 1, rng.integers(1, 4))
        targets.append(train.indices[positions[0]])
        support.data[positions[0]] = 0
        support.data[positions[anchors + 1 :]] = 0
    support.eliminate_zeros()
    targets = np.asarray(targets)
    if np.any(support[queries, targets]) or not np.all(train[queries, targets]):
        raise ValueError("Training targets must be held out from the support graph")
    return support, queries, targets


class PathFeatures:
    """Cache graph operators for one support graph. No target-dependent inputs."""

    def __init__(self, support, dd, gg, device):
        self.support = support
        self.device = device
        self.dd = tensor_sparse(rownorm(dd).T, device)
        self.dg = tensor_sparse(rownorm(support).T, device)
        self.gd = tensor_sparse(rownorm(support.T).T, device)
        self.gg = tensor_sparse(rownorm(gg).T, device)
        self.raw_gg = tensor_sparse(gg.T, device)
        self.raw_dg = tensor_sparse(support.T, device)
        self.gene_degree = torch.as_tensor(support.getnnz(axis=0), device=device).float()
        self.ppi_degree = torch.as_tensor(gg.getnnz(axis=1), device=device).float()
        self.disease_degree = torch.as_tensor(support.getnnz(axis=1), device=device).float()

    def batch(self, queries):
        anchors = torch.as_tensor(self.support[queries].toarray(), device=self.device).T
        known = anchors.bool().T
        seed = anchors / anchors.sum(0).clamp_min(1)
        query = torch.zeros((self.support.shape[0], len(queries)), device=self.device)
        rows = torch.as_tensor(queries, device=self.device)
        columns = torch.arange(len(queries), device=self.device)
        query[rows, columns] = 1
        neighbors = self.dd @ query
        donors = self.gd @ seed
        donors[rows, columns] = 0
        ontology = self.dg @ neighbors
        interaction = self.gg @ seed
        shared = self.dg @ donors
        overlap = self.raw_dg @ (self.raw_dg.transpose(0, 1) @ anchors)
        raw = self.raw_gg @ anchors
        # Paths of different lengths have different scales. Retain both absolute
        # mass and the relative prominence of each channel within the query.
        channels = [
            ontology,
            interaction,
            shared,
            self.dg @ (self.dd @ neighbors),
            self.gg @ ontology,
            self.gg @ interaction,
            self.gg @ shared,
            self.dg @ (self.dd @ donors),
            self.dg @ (self.gd @ interaction),
            self.dg @ (self.gd @ ontology),
            self.gg @ (self.gg @ interaction),
            self.raw_dg @ neighbors,
            overlap,
            raw,
            self.raw_gg @ interaction,
            self.raw_gg @ ontology,
        ]
        features = []
        for scores in channels:
            scores.masked_fill_(known.T, 0)
            features.append(torch.log1p(scores * 1000))
        for scores in channels[:6]:
            features.append(torch.log1p(scores / scores.amax(0).clamp_min(1e-9) * 100))
        for degree in (self.gene_degree, self.ppi_degree):
            features.append(degree.log1p()[:, None].expand_as(seed))
        for context in (
            anchors.sum(0),
            self.disease_degree @ neighbors,
            self.gene_degree @ seed,
            self.ppi_degree @ seed,
        ):
            features.append(context.log1p()[None, :].expand_as(seed))
        return torch.stack(features, dim=-1).transpose(0, 1).contiguous(), known


class PathRanker(nn.Module):
    """Score every gene with a shared MLP, optionally refine its top scores jointly."""

    def __init__(self, feature_count, attention=False, width=32, shortlist=256):
        super().__init__()
        self.shortlist = shortlist
        self.encoder = nn.Sequential(
            nn.Linear(feature_count, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.head = nn.Linear(width, 1)
        self.refiner = None
        if attention:
            self.refiner = nn.TransformerEncoderLayer(
                width,
                4,
                2 * width,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.correction = nn.Linear(width, 1)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)

    def forward(self, features, known):
        hidden = self.encoder(features.float())
        base = self.head(hidden).squeeze(-1).masked_fill(known, -torch.inf)
        if self.refiner is None:
            return base, base
        indices = base.topk(min(self.shortlist, base.size(1)), dim=1).indices
        tokens = hidden.gather(1, indices.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        delta = self.correction(self.refiner(tokens)).squeeze(-1)
        return base.scatter_add(1, indices, delta), base
