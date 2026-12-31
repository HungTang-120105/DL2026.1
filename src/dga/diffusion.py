"""Transparent propagation controls and evidence-dependent harmonic interpolation."""

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.preprocessing import normalize

from dga.data import topk


def tensor_sparse(matrix, device="cuda"):
    m = matrix.tocoo()
    return torch.sparse_coo_tensor(
        np.array([m.row, m.col]), m.data.astype(np.float32), m.shape, device=device
    ).coalesce()


def rownorm(m):
    return sp.csr_matrix(normalize(m, norm="l1", axis=1)).astype(np.float32)


def symnorm(m):
    degree = np.asarray(m.sum(1)).ravel()
    scale = 1 / np.sqrt(np.maximum(degree, 1e-12))
    return sp.diags(scale) @ m @ sp.diags(scale)


class Propagator:
    def __init__(self, train, dd, gg, device="cuda"):
        self.train = train
        self.device = device
        self.degree = np.asarray(train.sum(1)).ravel()
        self.b = torch.tensor(rownorm(train).toarray(), device=device)
        self.p = tensor_sparse(rownorm(dd), device)
        self.q = tensor_sparse(rownorm(gg), device)
        self.gene_degree = torch.tensor(np.asarray(train.sum(0)).ravel(), device=device)

    @torch.no_grad()
    def disease(self, restart=0.5, steps=12, adaptive_tau=None):
        if adaptive_tau is None:
            confidence = torch.full((len(self.degree), 1), restart, device=self.device)
        else:
            confidence = torch.tensor(
                self.degree / (self.degree + adaptive_tau), dtype=torch.float32, device=self.device
            )[:, None]
        f = self.b.clone()
        for _ in range(steps):
            f = confidence * self.b + (1 - confidence) * torch.sparse.mm(self.p, f)
        return f

    @torch.no_grad()
    def gene(self, f, restart=0.5, steps=4):
        base = f.T.contiguous()
        out = base.clone()
        for _ in range(steps):
            out = restart * base + (1 - restart) * torch.sparse.mm(self.q, out)
        return out.T.contiguous()

    @torch.no_grad()
    def collaborative(self):
        b = rownorm(self.train)
        sim = b @ b.T
        sim.setdiag(0)
        sim.eliminate_zeros()
        p = tensor_sparse(rownorm(topk(sim, 30)), self.device)
        return torch.sparse.mm(p, self.b)

    @torch.no_grad()
    def correct(self, scores, power=0.0):
        return scores / (1 + self.gene_degree[None, :]).pow(power)
