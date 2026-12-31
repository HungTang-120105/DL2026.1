"""Exact typed three-step channels and asymmetric heterogeneous-walk controls."""

import numpy as np
import scipy.sparse as sp
import torch

from dga.diffusion import rownorm, tensor_sparse

CHANNELS = ("DDDG", "DDGG", "DGDG", "DGGG")


def asymmetric_transition(train, dd, gg, disease_crossing=0.8, gene_crossing=0.8):
    """Different constant crossing masses; unsupported bridges stay within type."""
    if not 0 <= disease_crossing <= 1 or not 0 <= gene_crossing <= 1:
        raise ValueError("Crossing probabilities must be in [0, 1]")
    disease_has = np.asarray(train.sum(1)).ravel() > 0
    gene_has = np.asarray(train.sum(0)).ravel() > 0
    return rownorm(
        sp.bmat(
            [
                [
                    sp.diags(np.where(disease_has, 1 - disease_crossing, 1.0)) @ rownorm(dd),
                    disease_crossing * rownorm(train),
                ],
                [
                    gene_crossing * rownorm(train.T),
                    sp.diags(np.where(gene_has, 1 - gene_crossing, 1.0)) @ rownorm(gg),
                ],
            ],
            format="csr",
        )
    )


@torch.no_grad()
def three_step_channels(train, dd, gg, queries, crossing=0.8, device="cpu"):
    """Return raw channel masses whose sum equals the gene block of P cubed."""
    nd, _ = train.shape
    matrix = asymmetric_transition(train, dd, gg, crossing, crossing)
    aa = tensor_sparse(matrix[:nd, :nd].T, device)
    ab = tensor_sparse(matrix[:nd, nd:].T, device)
    ba = tensor_sparse(matrix[nd:, :nd].T, device)
    bb = tensor_sparse(matrix[nd:, nd:].T, device)
    initial = torch.zeros((nd, len(queries)), dtype=torch.float32, device=device)
    initial[torch.as_tensor(queries, device=device), torch.arange(len(queries), device=device)] = 1
    disease_once = torch.sparse.mm(aa, initial)
    gene_once = torch.sparse.mm(ab, initial)
    outputs = [
        torch.sparse.mm(ab, torch.sparse.mm(aa, disease_once)),
        torch.sparse.mm(bb, torch.sparse.mm(ab, disease_once)),
        torch.sparse.mm(ab, torch.sparse.mm(ba, gene_once)),
        torch.sparse.mm(bb, torch.sparse.mm(bb, gene_once)),
    ]
    return {name: value.T.cpu().numpy() for name, value in zip(CHANNELS, outputs, strict=True)}


def normalize_candidates(score, train, queries):
    """Mask observed support and normalize channels, preserving zero-path absence."""
    result = np.asarray(score, dtype=np.float32).copy()
    observed = train[queries].tocoo()
    result[observed.row, observed.col] = 0
    total = result.sum(1, keepdims=True)
    np.divide(result, total, out=result, where=total > 0)
    return result


@torch.no_grad()
def asymmetric_scores(
    train,
    dd,
    gg,
    queries,
    disease_crossing=0.8,
    gene_crossing=0.8,
    restart=0.5,
    device="cpu",
    tolerance=1e-7,
    max_steps=100,
):
    nd, ng = train.shape
    matrix = asymmetric_transition(train, dd, gg, disease_crossing, gene_crossing)
    operator = tensor_sparse(matrix.T, device)
    initial = torch.zeros((nd + ng, len(queries)), dtype=torch.float32, device=device)
    initial[torch.as_tensor(queries, device=device), torch.arange(len(queries), device=device)] = 1
    state = initial.clone()
    for step in range(max_steps):
        update = restart * initial + (1 - restart) * torch.sparse.mm(operator, state)
        residual = float((update - state).abs().max())
        state = update
        if residual < tolerance:
            break
    return state[nd:].T.cpu().numpy(), dict(
        disease_crossing=disease_crossing,
        gene_crossing=gene_crossing,
        restart=restart,
        steps=step + 1,
        residual=residual,
    )
