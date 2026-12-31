"""Query-conditioned conservative attention on the observed biological graph."""

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from dga.diffusion import rownorm, tensor_sparse
from dga.r3_paths import asymmetric_transition


class TransportGraph:
    def __init__(self, support, dd, gg, device="cpu", shuffle_seed=None):
        self.nd, self.ng = support.shape
        self.support = support.tocsr()
        matrix = asymmetric_transition(support, dd, gg).tocsr()
        empty = np.asarray(matrix.sum(1)).ravel() == 0
        matrix = rownorm(matrix + sp.diags(empty.astype(np.float32)))
        self.forward = tensor_sparse(matrix, device)
        self.backward = tensor_sparse(matrix.T, device)
        dg_degree = np.r_[np.asarray(support.sum(1)).ravel(), np.asarray(support.sum(0)).ravel()]
        side = sp.block_diag([dd, gg], format="csr")
        side_degree = np.asarray(side.sum(1)).ravel()
        neighbor_degree = np.asarray(rownorm(side) @ np.log1p(dg_degree)).ravel()
        continuous = np.stack([np.log1p(dg_degree), np.log1p(side_degree), neighbor_degree], 1) / 10
        self.query_context = torch.as_tensor(
            continuous[: self.nd].copy(), dtype=torch.float32, device=device
        )
        if shuffle_seed is not None:
            rng = np.random.default_rng(shuffle_seed)
            permutation = np.r_[rng.permutation(self.nd), self.nd + rng.permutation(self.ng)]
            continuous = continuous[permutation]
        else:
            permutation = np.arange(self.nd + self.ng)
        self.permutation = torch.as_tensor(permutation, device=device)
        node_type = np.r_[np.zeros(self.nd), np.ones(self.ng)]
        self.node_context = torch.as_tensor(
            np.c_[continuous, node_type], dtype=torch.float32, device=device
        )

    def known(self, queries, device):
        return torch.as_tensor(self.support[np.asarray(queries)].toarray() != 0, device=device)


def transport_step(graph, state, potential):
    """P_q(i,j)=P(i,j)u_q(j)/(P u_q)(i), evaluated with two sparse products."""
    normalizer = torch.sparse.mm(graph.forward, potential).clamp_min(1e-12)
    return potential * torch.sparse.mm(graph.backward, state / normalizer)


class EvidenceTransport(nn.Module):
    def __init__(self, mode="local", hidden=16):
        super().__init__()
        if mode not in {"fixed", "global", "query", "local", "shuffled"}:
            raise ValueError(mode)
        self.mode = mode
        self.node = nn.Linear(5, hidden)
        self.query = nn.Linear(3, hidden, bias=False)
        self.hop = nn.Parameter(torch.empty(4, hidden))
        nn.init.normal_(self.hop, std=0.05)
        self.output = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        self.stop_logits = nn.Parameter(torch.tensor([0.0, 2.0, 0.0]))

    def potential(self, graph, queries, step, state):
        features = graph.node_context
        if self.mode in {"global", "query"}:
            features = torch.cat([torch.zeros_like(features[:, :3]), features[:, 3:]], 1)
        context = graph.query_context[queries]
        if self.mode == "global":
            context = torch.zeros_like(context)
        # Dynamic evidence is destination-local information, not an extra loss/head.
        flow = torch.log1p((graph.nd + graph.ng) * state[graph.permutation]) / 10
        if self.mode in {"global", "query"}:
            flow = torch.zeros_like(flow)
        static = torch.nn.functional.linear(features, self.node.weight[:, :4], self.node.bias)
        dynamic = flow[..., None] * self.node.weight[:, 4]
        hidden = static[:, None] + dynamic + self.query(context)[None] + self.hop[step]
        logits = self.output(torch.tanh(hidden)).squeeze(-1)
        return logits.clamp(-8, 8).exp()

    def forward(self, graph, queries):
        queries = torch.as_tensor(queries, dtype=torch.long, device=graph.node_context.device)
        state = torch.zeros((graph.nd + graph.ng, len(queries)), device=queries.device)
        state[queries, torch.arange(len(queries), device=queries.device)] = 1
        outputs = []
        for step in range(4):
            potential = (
                torch.ones_like(state)
                if self.mode == "fixed"
                else self.potential(graph, queries, step, state)
            )
            state = transport_step(graph, state, potential)
            if step >= 1:
                outputs.append(state[graph.nd :].T)
        return (torch.stack(outputs, -1) * self.stop_logits.softmax(0)).sum(-1)


def candidate_logits(probability, known):
    """Same support exclusion, candidate normalization and floor as the path scorer."""
    probability = probability.masked_fill(known, 0)
    probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-30)
    return torch.log(probability.shape[1] * probability + 1e-4)
