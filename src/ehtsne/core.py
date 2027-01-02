"""Early hierarchization: successive runs on 4, 8, 16, ..., N points."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .backends import get_backend
from .tree import binatree

_SQUARE = 0.01 * np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])


@dataclass
class EHLevel:
    """Run on one level: ``embedding[i]`` is the location of ``X[indices[i]]``."""

    indices: np.ndarray
    perplexity: float
    loss: float
    embedding: np.ndarray


@dataclass
class EHResult:
    embedding: np.ndarray
    loss: float
    tree: object
    levels: list = field(repr=False)


def _pca(X, n_components):
    """Centered principal component scores (all of them if there are few)."""
    X = X - X.mean(axis=0)
    n, d = X.shape
    k = min(n, d, n_components)
    if min(n, d) > 2000 and k < min(n, d) // 10:
        from scipy.sparse.linalg import svds

        U, s, _ = svds(X, k=k, random_state=0)
        top = np.argsort(-s)
        return U[:, top] * s[top]
    if n > d:
        _, V = np.linalg.eigh(X.T @ X)
        return X @ V[:, ::-1][:, :k]
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * s[:k]


def ehtsne(
    X,
    perplexity=30.0,
    n_iter=None,
    backend="sklearn",
    tree="kd",
    shrinkage=0.25,
    n_pca=64,
    backend_params=None,
    verbose=False,
):
    """Neighbor embedding in 2D with early hierarchization.

    The data are hierarchized in a space-partitioning binary tree. The backend
    runs on the prototypes of the successive tree levels (4, 8, 16, ... points)
    and then on all data. Each run starts from the result of the previous one,
    where each point has been split into its two children.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
        At least 4 samples.
    perplexity : float
        Final perplexity; it is limited to half the number of points in the
        first levels. For UMAP, this is the number of neighbors.
    n_iter : int or None
        Number of iterations on each level; None for the default value of the
        backend (1000 for t-SNE).
    backend : str, Backend, or callable
        "sklearn", "opentsne", "torchdr", "umap", "basic", a Backend instance,
        or a function ``f(X, Y0, perplexity, n_iter)`` returning the embedding.
    tree : {"kd", "vp"}
        See :func:`binatree`.
    shrinkage : float
        Scaling factor of the embedding from one level to the next.
    n_pca : int or None
        Maximum number of principal components to keep; None to skip PCA.
    backend_params : dict or None
        Keyword arguments for the backend given by its name.
    verbose : bool

    Returns
    -------
    EHResult
        With fields ``embedding``, ``loss``, ``tree`` and ``levels``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 4:
        raise ValueError("X must be a 2D array with at least 4 rows")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values")
    n = X.shape[0]
    engine = get_backend(backend, **(backend_params or {}))
    if n_iter is None:
        n_iter = engine.default_n_iter
    if n_pca is not None:
        X = _pca(X, n_pca)

    T = binatree(X, tree)
    levels = []
    Y = momenta = None
    for k in range(2, T.depth + 2):
        if k <= T.depth:
            idx = T.levels[k].prototypes
            parent = np.repeat(np.arange(2 ** (k - 1)), 2)
        else:  # all points, gathered by leaf
            idx = T.leaves.order
            parent = np.repeat(np.arange(len(T.leaves)), np.diff(T.leaves.offsets))
        if k == 2:
            Y0 = _SQUARE.copy()
        else:  # mitosis
            Y0 = (Y - Y.mean(axis=0))[parent]
            if momenta is not None:
                momenta = tuple(m[parent] for m in momenta)
        if momenta is not None:
            momenta = (shrinkage * momenta[0], shrinkage**2 * momenta[1])

        perp = max(2.0, min(2 ** (k - 1), float(perplexity)))
        Y, loss, momenta = engine.run(X[idx], shrinkage * Y0, perp, n_iter, momenta)
        Y = np.asarray(Y, dtype=float)
        if Y.shape != Y0.shape or not np.isfinite(Y).all():
            raise RuntimeError(f"the backend failed on the level with {len(idx)} points")
        levels.append(EHLevel(idx, perp, float(loss), Y))
        if verbose:
            print(f"{len(idx):8d}/{n} points, perplexity {perp:g}, loss {loss:.4f}")

    embedding = np.empty_like(Y)
    embedding[idx] = Y
    return EHResult(embedding, float(loss), T, levels)


class EHTSNE(TransformerMixin, BaseEstimator):
    """scikit-learn estimator around :func:`ehtsne` (same parameters).

    Attributes
    ----------
    embedding_ : array of shape (n_samples, 2)
    loss_ : float
        Final cost (KL divergence in t-SNE), or NaN if the backend has none.
    tree_, levels_ : tree and intermediate results
    """

    def __init__(
        self,
        perplexity=30.0,
        n_iter=None,
        backend="sklearn",
        tree="kd",
        shrinkage=0.25,
        n_pca=64,
        backend_params=None,
        verbose=False,
    ):
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.backend = backend
        self.tree = tree
        self.shrinkage = shrinkage
        self.n_pca = n_pca
        self.backend_params = backend_params
        self.verbose = verbose

    def fit(self, X, y=None):
        res = ehtsne(X, **self.get_params(deep=False))
        self.embedding_ = res.embedding
        self.loss_ = res.loss
        self.tree_ = res.tree
        self.levels_ = res.levels
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_
