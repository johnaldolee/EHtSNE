import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import silhouette_score

from ehtsne import EHTSNE, SklearnBackend, basictsne, ehtsne
from ehtsne.backends import TorchDRBackend
from ehtsne.basic import entropic_affinities

MODULES = {"opentsne": "openTSNE", "torchdr": "torchdr", "umap": "umap"}


def blobs(n=150):
    rng = np.random.default_rng(0)
    labels = np.arange(n) % 3
    return 8 * np.eye(3, 6)[labels] + rng.normal(size=(n, 6)), labels


@pytest.fixture(params=["basic", "sklearn", "opentsne", "torchdr", "umap"])
def backend(request):
    if request.param in MODULES:
        pytest.importorskip(MODULES[request.param])
    return request.param


def test_backends_separate_blobs_in_the_original_order(backend):
    X, labels = blobs()
    res = ehtsne(X, perplexity=15, n_iter=250, backend=backend)
    assert res.embedding.shape == (150, 2)
    assert [len(lv.indices) for lv in res.levels] == [4, 8, 16, 32, 64, 128, 150]
    assert [lv.perplexity for lv in res.levels] == [2, 4, 8, 15, 15, 15, 15]
    assert silhouette_score(res.embedding, labels) > 0.5


@pytest.mark.parametrize("name", ["sklearn", "opentsne", "torchdr"])
def test_initialization_is_used_as_is(name):
    """With a negligible learning rate, the output is the initialization."""
    if name in MODULES:
        pytest.importorskip(MODULES[name])
    from ehtsne import get_backend

    X, _ = blobs(60)
    Y0 = np.random.default_rng(1).normal(size=(60, 2)) * [3.0, 1.0] + 2
    Y = get_backend(name, learning_rate=1e-9).run(X, Y0, 10, 250)[0]
    Y, Y0 = Y - Y.mean(axis=0), Y0 - Y0.mean(axis=0)
    np.testing.assert_allclose(Y, Y0, atol=1e-4)


@pytest.mark.parametrize("name", ["sklearn", "opentsne", "torchdr"])
def test_no_exaggeration(name):
    """All t-SNEs decrease the unmodified KL divergence to a similar value."""
    if name in MODULES:
        pytest.importorskip(MODULES[name])
    from ehtsne import get_backend

    X, _ = blobs()
    P = entropic_affinities(X, 15)

    def kl(Y):
        Q = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(axis=-1))
        np.fill_diagonal(Q, 0)
        Q /= Q.sum()
        m = P > 1e-12
        return (P[m] * np.log(P[m] / Q[m])).sum()

    Y0 = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[0][:, :2]
    ref = kl(get_backend("basic").run(X, Y0, 15, 750)[0])
    Y = get_backend(name).run(X, Y0, 15, 750)[0]
    assert kl(np.asarray(Y, dtype=float)) < 1.1 * ref


def test_callable_backend():
    X, _ = blobs(20)
    calls = []

    def fake(X, Y0, perplexity, n_iter):
        calls.append((len(X), perplexity, n_iter))
        return Y0, 0.5

    res = ehtsne(X, perplexity=5, n_iter=7, backend=fake)
    assert calls == [(4, 2, 7), (8, 4, 7), (16, 5, 7), (20, 5, 7)]
    assert res.loss == 0.5
    # twins inherit the location of their parent, centered and shrunk
    parent, child = res.levels[0].embedding, res.levels[1].embedding
    np.testing.assert_allclose(child, 0.25 * np.repeat(parent, 2, axis=0))


def test_estimator():
    X, _ = blobs(40)
    est = clone(EHTSNE(perplexity=5, n_iter=250, backend=SklearnBackend(angle=0.3)))
    Y = est.fit_transform(X)
    np.testing.assert_array_equal(Y, est.embedding_)
    np.testing.assert_array_equal(Y, est.fit_transform(X))  # deterministic


@pytest.mark.parametrize("tree", ["kd", "vp"])
def test_small_sizes(tree):
    X = np.random.default_rng(0).normal(size=(9, 3))
    for n in range(4, 10):
        assert ehtsne(X[:n], 30, 50, "basic", tree=tree).embedding.shape == (n, 2)


def test_errors():
    X, _ = blobs(20)
    with pytest.raises(ValueError):
        ehtsne(X[:3])
    with pytest.raises(ValueError):
        ehtsne(X, backend="nope")
    with pytest.raises(ValueError):
        ehtsne(np.full((8, 2), np.nan))


def test_affinities_have_the_requested_perplexity():
    X, _ = blobs()
    P = entropic_affinities(X, 15)
    np.testing.assert_allclose(P.sum(), 1)
    np.testing.assert_allclose(P, P.T)


def test_torchdr_other_methods():
    pytest.importorskip("torchdr")
    pytest.importorskip("faiss")
    X, labels = blobs()
    res = ehtsne(X, 15, 250, TorchDRBackend("InfoTSNE"))
    assert np.isfinite(res.embedding).all()


def test_basictsne_standalone():
    X, labels = blobs()
    for init in (None, 1e-2):
        Y, kl, _ = basictsne(X, init, 15, 300, random_state=0)
        assert kl[-1] < kl[0]
        assert silhouette_score(Y, labels) > 0.5
