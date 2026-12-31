import numpy as np
import pytest

from ehtsne import binatree


@pytest.mark.parametrize("kind", ["kd", "vp"])
@pytest.mark.parametrize("n", [1, 2, 4, 5, 7, 8, 100, 257])
def test_levels_are_balanced_partitions(n, kind):
    X = np.random.default_rng(n).normal(size=(n, 3))
    T = binatree(X, kind)
    assert T.depth == int(np.log2(n))
    for k, level in enumerate(T.levels):
        sizes = np.diff(level.offsets)
        assert len(level) == 2**k == len(sizes)
        assert sizes.max() - sizes.min() <= 1
        np.testing.assert_array_equal(np.sort(level.order), np.arange(n))
    assert np.diff(T.leaves.offsets).max() <= 2


def test_children_and_prototypes():
    X = np.random.default_rng(0).normal(size=(50, 4))
    T = binatree(X)
    for k in range(T.depth):
        for b in range(2**k):
            v = T.levels[k].branch(b)
            kids = np.r_[T.levels[k + 1].branch(2 * b), T.levels[k + 1].branch(2 * b + 1)]
            np.testing.assert_array_equal(np.sort(kids), np.sort(v))
            d = ((X[v] - X[v].mean(axis=0)) ** 2).sum(axis=1)
            i = np.flatnonzero(T.levels[k].prototypes[b] == v)[0]
            assert d[i] <= d.min() * (1 + 1e-6)


def test_duplicates():
    T = binatree(np.zeros((9, 2)))
    np.testing.assert_array_equal(np.sort(T.leaves.order), np.arange(9))
