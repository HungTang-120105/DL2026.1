import numpy as np
import scipy.sparse as sp
import torch

from dga.evidence_transport import (
    EvidenceTransport,
    TransportGraph,
    candidate_logits,
    transport_step,
)
from dga.path_study import PairScorer, PathNetwork, pair_features, ranking_loss
from dga.scaled_transport import ScaledEvidenceTransport, relation_transport_step


def example():
    support = sp.csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], np.float32))
    return TransportGraph(
        support,
        sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]]),
        sp.csr_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 0.3], [0.0, 0.3, 0.0]]),
    )


def test_typed_pair_features_match_two_hop_paths():
    graph = example()
    matrix = graph.forward.to_dense()
    features = pair_features(graph, [0, 1])
    for offset, adjacency in enumerate((matrix.sign(), matrix)):
        for channel, nodes in enumerate((slice(0, 2), slice(2, 5))):
            expected = adjacency[:2, nodes] @ adjacency[nodes, 2:]
            scale = 1 if offset == 0 else graph.ng
            torch.testing.assert_close(
                features[:, :, 2 * offset + channel], (scale * expected).log1p()
            )


def test_path_study_gradients_and_known_candidate_exclusion():
    graph = example()
    queries = [0, 1]
    known = graph.known(queries, "cpu")
    target = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    for model in (EvidenceTransport(), PairScorer(EvidenceTransport()), PathNetwork()):
        logits = candidate_logits(model(graph, queries), known)
        loss = ranking_loss(logits, known, target, pairwise=True)
        torch.testing.assert_close(
            loss, ranking_loss(logits.masked_fill(known, 1000), known, target, True)
        )
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert any(p.grad.abs().sum() > 0 for p in model.parameters())


def test_factorized_attention_matches_explicit_transition_and_conserves_mass():
    graph = example()
    state = torch.rand(5, 2)
    state /= state.sum(0)
    potential = torch.rand(5, 2) + 0.1
    actual = transport_step(graph, state, potential)
    matrix = graph.forward.to_dense()
    expected = []
    for query in range(2):
        operator = matrix * potential[:, query][None]
        operator /= operator.sum(1, keepdim=True)
        expected.append(operator.T @ state[:, query])
    torch.testing.assert_close(actual, torch.stack(expected, 1))
    torch.testing.assert_close(actual.sum(0), state.sum(0))
    neutral = transport_step(graph, state, torch.ones_like(potential))
    torch.testing.assert_close(neutral, matrix.T @ state)


def test_neural_transport_gradients_and_candidate_filter():
    graph = example()
    model = EvidenceTransport("local")
    probability = model(graph, [0, 1])
    known = graph.known([0, 1], "cpu")
    logits = candidate_logits(probability, known)
    assert torch.isfinite(logits).all()
    loss = -logits.masked_fill(known, -1e9).log_softmax(1)[1, 0]
    loss.backward()
    assert model.output.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.output.weight.grad).all()


def test_isolated_nodes_keep_probability():
    graph = TransportGraph(sp.csr_matrix((2, 3)), sp.csr_matrix((2, 2)), sp.csr_matrix((3, 3)))
    state = torch.eye(5)
    torch.testing.assert_close(transport_step(graph, state, torch.rand(5, 5) + 0.1), state)


def test_relation_transport_matches_dense_rows_and_preserves_mass():
    graph = example()
    state = torch.rand(5, 2)
    potential = torch.rand(5, 2, 2) + 0.1
    matrix = graph.forward.to_dense()
    source_type = graph.node_context[:, 3].long()
    expected = []
    for query in range(2):
        weighted = matrix * potential[:, query, source_type].T
        expected.append((weighted / weighted.sum(1, keepdim=True)).T @ state[:, query])
    actual = relation_transport_step(graph, state, potential)
    torch.testing.assert_close(actual, torch.stack(expected, 1))
    torch.testing.assert_close(actual.sum(0), state.sum(0))
    torch.testing.assert_close(
        relation_transport_step(graph, state, potential[:, :, :1].expand_as(potential)),
        transport_step(graph, state, potential[:, :, 0]),
    )


def test_scaled_transport_starts_at_base_walk_and_learns():
    graph = example()
    queries = [0, 1]
    expected = EvidenceTransport("fixed")(graph, queries)
    for relation_aware, n_parameters in [(False, 4707), (True, 4803)]:
        model = ScaledEvidenceTransport(relation_aware=relation_aware)
        assert sum(parameter.numel() for parameter in model.parameters()) == n_parameters
        torch.testing.assert_close(model(graph, queries), expected)
        torch.nn.init.normal_(model.output.weight, std=0.01)
        known = graph.known(queries, "cpu")
        logits = candidate_logits(model(graph, queries), known)
        loss = -logits.masked_fill(known, -1e9).log_softmax(1)[1, 0]
        loss.backward()
        grad = model.residual[1].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
