"""Fixed held-out targets and corruption of training evidence only."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path


@dataclass
class Split:
    train: sp.csr_matrix
    val: sp.csr_matrix
    test: sp.csr_matrix
    removed: sp.csr_matrix
    region: np.ndarray
    base_degree: np.ndarray


def split_edges(dg, seed):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for d in range(dg.shape[0]):
        genes = rng.permutation(dg.indices[dg.indptr[d] : dg.indptr[d + 1]])
        n = len(genes)
        nv, nt = (max(1, int(n * 0.1)), max(1, int(n * 0.2))) if n >= 3 else (0, 0)
        va.extend((d, int(g)) for g in genes[:nv])
        te.extend((d, int(g)) for g in genes[nv : nv + nt])
        tr.extend((d, int(g)) for g in genes[nv + nt :])

    def matrix(edges):
        e = np.array(edges, dtype=int).reshape(-1, 2)
        return sp.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=dg.shape)

    return matrix(tr), matrix(va), matrix(te)


def region_mask(dd, seed, fraction=0.2):
    """Select nearest ontology neighbors of a random root without inspecting DG edges."""
    rng = np.random.default_rng(seed + 10000)
    root = int(rng.integers(dd.shape[0]))
    dist = shortest_path(dd, directed=False, indices=root, unweighted=True)
    order = np.lexsort((rng.random(dd.shape[0]), dist))
    mask = np.zeros(dd.shape[0], bool)
    mask[order[: max(1, int(len(mask) * fraction))]] = True
    return mask


def make_split(dg, dd, seed, setting, severity=0.8):
    base, val, test = split_edges(dg, seed)
    region = region_mask(dd, seed)
    rng = np.random.default_rng(seed + 20000)
    coo = base.tocoo()
    remove = np.zeros(base.nnz, bool)
    # Localized and scattered disease masking have the same per-disease retention rule.
    if setting in ("localized", "cold_region"):
        chosen = region
    elif setting == "scattered":
        chosen = np.zeros(dg.shape[0], bool)
        chosen[rng.choice(dg.shape[0], region.sum(), replace=False)] = True
    elif setting in ("standard", "random_edges"):
        chosen = region
    else:
        raise ValueError(setting)
    if setting != "standard":
        for d in np.flatnonzero(chosen):
            idx = np.flatnonzero(coo.row == d)
            count = len(idx) if setting == "cold_region" else int(np.ceil(severity * len(idx)))
            remove[rng.permutation(idx)[:count]] = True
        if setting == "random_edges":
            budget = remove.sum()
            remove[:] = False
            remove[rng.choice(base.nnz, budget, replace=False)] = True
    removed = sp.csr_matrix((coo.data[remove], (coo.row[remove], coo.col[remove])), shape=dg.shape)
    train = (base - removed).tocsr()
    assert train.multiply(val).nnz == train.multiply(test).nnz == val.multiply(test).nnz == 0
    assert (train + val + test + removed != dg).nnz == 0
    return Split(train, val, test, removed, region, np.asarray(base.sum(1)).ravel())
