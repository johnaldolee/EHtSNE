"""Adapters to the methods of neighbor embedding that do the actual work.

A backend must (i) start from the given 2D coordinates and (ii) run without
early exaggeration. Any callable ``f(X, Y0, perplexity, n_iter)`` that returns
the final coordinates, or a pair ``(coordinates, loss)``, is accepted too.

About learning rates: the reference is n_samples / alpha with alpha = 1 (no
exaggeration). scikit-learn and TorchDR keep the factor 4 of the gradient of
the KL divergence, whereas openTSNE drops it, so that n_samples / 4 in the
former is equivalent to n_samples in the latter.
"""

import inspect
import logging

import numpy as np

from .basic import basictsne, entropic_affinities


class Backend:
    """Base class. Subclasses implement :meth:`run`."""

    #: number of iterations per level if the user does not specify any
    default_n_iter = 1000
    #: whether :meth:`run` accepts and returns momenta
    inherits_momenta = False

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        """Return ``(Y, loss, momenta)``."""
        raise NotImplementedError


class CallableBackend(Backend):
    """Wrap a function ``f(X, Y0, perplexity, n_iter)``."""

    def __init__(self, func):
        self.func = func

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        out = self.func(X, Y0, perplexity, n_iter)
        Y, loss = out if isinstance(out, tuple) else (out, np.nan)
        return Y, loss, None


class BasicBackend(Backend):
    """Exact in-house t-SNE; the only one that inherits momenta."""

    inherits_momenta = True

    def __init__(self, dof=1.0, accelerate=False):
        self.dof = dof
        self.accelerate = accelerate

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        Y, kl, momenta = basictsne(
            X, Y0, perplexity, n_iter, dof=self.dof, exaggeration=(1, 0),
            accelerate=self.accelerate, momenta=momenta,
        )
        return Y, kl[-1], momenta


class SklearnBackend(Backend):
    """``sklearn.manifold.TSNE`` (at least 250 iterations per level).

    The exact gradient is used up to ``exact_below`` points, Barnes-Hut beyond.
    Other keyword arguments are passed to ``TSNE``.
    """

    def __init__(self, learning_rate="auto", exact_below=128, **kwargs):
        self.learning_rate = learning_rate
        self.exact_below = exact_below
        self.kwargs = kwargs

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        from sklearn.manifold import TSNE

        n = X.shape[0]
        # not sklearn's own "auto", which is never less than 50
        lr = n / 4 if self.learning_rate == "auto" else self.learning_rate
        iters = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
        params = {
            "method": "exact" if n <= self.exact_below else "barnes_hut",
            "random_state": 0,
            iters: n_iter,
            **self.kwargs,
        }
        tsne = TSNE(
            n_components=Y0.shape[1], perplexity=perplexity, early_exaggeration=1.0,
            learning_rate=lr, init=Y0.astype(np.float32), **params,
        )
        Y = tsne.fit_transform(X)
        return Y, tsne.kl_divergence_, None


class OpenTSNEBackend(Backend):
    """``openTSNE.TSNE``. Keyword arguments are passed to ``TSNE``."""

    def __init__(self, learning_rate="auto", **kwargs):
        self.learning_rate = learning_rate
        self.kwargs = kwargs

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        from openTSNE import TSNE
        from openTSNE.affinity import PrecomputedAffinities

        lr = X.shape[0] if self.learning_rate == "auto" else self.learning_rate
        tsne = TSNE(**{
            "n_components": Y0.shape[1], "perplexity": perplexity, "learning_rate": lr,
            "early_exaggeration_iter": 0, "early_exaggeration": 1, "exaggeration": None,
            "n_iter": n_iter, "random_state": 0, "initialization": Y0.copy(), **self.kwargs,
        })
        affinities = None
        if 3 * perplexity > X.shape[0] - 1:
            # openTSNE would lower the perplexity: compute exact affinities
            affinities = PrecomputedAffinities(entropic_affinities(X, perplexity))
        # openTSNE warns about any initialization that is not tiny
        log = logging.getLogger("openTSNE.tsne")
        level = log.level
        log.setLevel(logging.ERROR)
        try:
            Y = tsne.fit(X, affinities=affinities)
        finally:
            log.setLevel(level)
        return np.asarray(Y), Y.kl_divergence, None


class TorchDRBackend(Backend):
    """Any neighbor embedding of TorchDR with early exaggeration and ``init``.

    Parameters
    ----------
    method : str or class
        Name of a class of ``torchdr`` ("TSNE" by default), or the class itself.
    device : str
        "cpu", "cuda", "mps", ... or "auto" (GPU if CUDA is available).
    **kwargs
        Passed to the class.
    """

    def __init__(self, method="TSNE", learning_rate="auto", device="auto", **kwargs):
        self.method = method
        self.learning_rate = learning_rate
        self.device = device
        self.kwargs = kwargs

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        import torch
        import torchdr

        cls = getattr(torchdr, self.method) if isinstance(self.method, str) else self.method
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        Y0 = torch.as_tensor(np.array(Y0), dtype=torch.float32)
        params = {
            "n_components": Y0.shape[1], "max_iter": n_iter, "device": device,
            "lr": X.shape[0] / 4 if self.learning_rate == "auto" else self.learning_rate,
            # TorchDR rescales init to a standard deviation of init_scaling
            # along the 1st axis: this value leaves Y0 unchanged
            "init": Y0, "init_scaling": float(Y0[:, 0].std()),
            "early_exaggeration_coeff": 1.0, "early_exaggeration_iter": 0,
            "random_state": 0, **self.kwargs,
        }
        names = inspect.signature(cls).parameters
        params["perplexity" if "perplexity" in names else "n_neighbors"] = perplexity
        model = cls(**params)
        Y = model.fit_transform(torch.as_tensor(np.array(X), dtype=torch.float32))
        return Y.detach().cpu().numpy(), np.nan, None


class UMAPBackend(Backend):
    """``umap.UMAP``; the perplexity gives the number of neighbors.

    UMAP always rescales its initialization, hence the shrinkage between levels
    has no effect. The "adam" optimizer (umap-learn 0.6 or later) preserves the
    aspect ratio, whereas the legacy one stretches each axis separately.
    Keyword arguments are passed to ``UMAP``.
    """

    default_n_iter = None  # let UMAP decide (500, or 200 for large data)

    def __init__(self, optimizer="adam", jitter=1e-3, random_state=0, **kwargs):
        self.optimizer = optimizer
        self.jitter = jitter
        self.random_state = random_state
        self.kwargs = kwargs

    def run(self, X, Y0, perplexity, n_iter, momenta=None):
        from umap import UMAP

        # umap-learn expects distinct initial locations
        rng = np.random.default_rng(self.random_state)
        spread = np.sqrt(Y0.var(axis=0).mean())
        Y0 = Y0 + self.jitter * spread * rng.standard_normal(Y0.shape)
        params = dict(self.kwargs)
        if self.optimizer is not None:
            if "optimizer" not in inspect.signature(UMAP).parameters:
                raise ImportError(
                    "UMAPBackend needs umap-learn >= 0.6; with older versions, use "
                    "optimizer=None (the aspect ratio of each level gets lost)"
                )
            params["optimizer"] = self.optimizer
        if self.random_state is not None:
            params.setdefault("n_jobs", 1)
        model = UMAP(
            n_components=Y0.shape[1], n_neighbors=max(2, int(round(perplexity))),
            n_epochs=n_iter, init=Y0.astype(np.float32), random_state=self.random_state,
            **params,
        )
        return model.fit_transform(X), np.nan, None


BACKENDS = {
    "basic": BasicBackend,
    "sklearn": SklearnBackend,
    "opentsne": OpenTSNEBackend,
    "torchdr": TorchDRBackend,
    "umap": UMAPBackend,
}


def get_backend(backend, **params):
    """Return a :class:`Backend` from a name, a backend, or a callable."""
    if isinstance(backend, str):
        try:
            return BACKENDS[backend.lower()](**params)
        except KeyError:
            raise ValueError(
                f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}"
            ) from None
    if params:
        raise ValueError("backend_params requires a backend given by its name")
    if isinstance(backend, Backend):
        return backend
    if callable(backend):
        return CallableBackend(backend)
    raise TypeError("backend must be a name, a Backend, or a callable")
