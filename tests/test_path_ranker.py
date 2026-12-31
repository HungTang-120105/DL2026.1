import numpy as np
import scipy.sparse as sp
import torch
from torch.nn.functional import cross_entropy

from dga.path_ranker import PathFeatures, PathRanker, training_episode


def test_episode_hides_positive_and_both_rankers_exclude_anchors():
    train = sp.csr_matrix([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 1, 0]], dtype=np.float32)
    support, queries, targets = training_episode(train, seed=0)
    assert set(queries) == {0, 1}
    assert np.all((support.getnnz(1)[queries] >= 1) & (support.getnnz(1)[queries] <= 3))
    assert np.all(train[queries, targets] == 1)
    assert np.all(support[queries, targets] == 0)
    assert (support[2] != train[2]).nnz == 0
    dd = sp.eye(3, dtype=np.float32, format="csr")
    gg = sp.eye(5, dtype=np.float32, format="csr")
    features, known = PathFeatures(support, dd, gg, "cpu").batch(queries)
    assert torch.equal(known, torch.tensor(support[queries].toarray(), dtype=torch.bool))
    for attention in (False, True):
        model = PathRanker(features.size(-1), attention=attention, shortlist=2)
        scores, _ = model(features, known)
        assert torch.isneginf(scores[known]).all()
        assert torch.isfinite(scores[~known]).all()
        loss = cross_entropy(scores, torch.tensor(targets, dtype=torch.long))
        assert torch.isfinite(loss)
        loss.backward()
