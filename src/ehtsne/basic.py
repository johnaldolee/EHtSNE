"""Exact t-SNE with quadratic complexity (counterpart of basictsne.m)."""

import numpy as np

_LOG_TINY = -746.0  # exp() is zero below this value in double precision


def _sq_distances(X):
    G = X @ X.T
    g = np.diag(G)
    D = (g[:, None] - G) + (g[:, None] - G).T
    np.maximum(D, 0, out=D)
    np.fill_diagonal(D, 0)
    return D


def _similarities(D, prec):
    """Row-wise Gaussian softmax of the half squared distances ``D``."""
    zero = np.abs(D) <= 1e-64
    shift = np.where(zero, np.inf, D).min(axis=1, keepdims=True)
    logs = -prec[:, None] * (D - shift)
    logs[zero] = _LOG_TINY
    S = np.exp(logs)
    total = S.sum(axis=1, keepdims=True)
    return S / total, logs - np.log(total)


def entropic_affinities(X, perplexity, max_iter=100, tol=1e-3):
    """Symmetrized Gaussian affinities ``p_ij`` with the given perplexity."""
    n = X.shape[0]
    D = 0.5 * _sq_distances(X)
    target = np.log(max(2.0, abs(perplexity)))
    if not np.any(D > 1e-64, axis=1).all():
        raise ValueError("some points coincide with all the others")
    low = np.where(np.abs(D) <= 1e-64, np.inf, D).min(axis=1)
    prec = 1.0 / (D.sum(axis=1) / (n - 1) - low + np.finfo(float).tiny)
    # Newton's method on the entropies, with bounded steps
    for _ in range(max_iter):
        P, logP = _similarities(D, prec)
        gap = -(P * logP).sum(axis=1) - target
        if np.all(np.abs(gap) < tol * abs(target)):
            break
        slope = (P * (1 + logP) * (D - (P * D).sum(axis=1, keepdims=True))).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.nan_to_num(gap / slope)
        prec = prec - np.clip(step, -prec / 2, prec / 2)
    return 0.5 / n * (P + P.T)


def basictsne(
    X,
    Y=None,
    perplexity=32.0,
    n_iter=1000,
    dof=1.0,
    exaggeration=(12.0, 0.25),
    accelerate=True,
    momenta=None,
    n_components=2,
    random_state=None,
):
    """Exact t-SNE.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
    Y : None, float, or array of shape (n_samples, n_components)
        Initial coordinates: random, PCA with this scale, or used as is.
    perplexity, n_iter : float, int
    dof : float
        Degrees of freedom of the Student t similarities.
    exaggeration : (float, float)
        Early exaggeration factor and duration (a fraction of ``n_iter`` if it
        is not larger than 1). ``(1, 0)`` disables it.
    accelerate : bool
        Nesterov-Adam with a diagonal Hessian estimate, instead of gradient
        descent with momentum and learning rate ``n_samples``.
    momenta : None or (array, array)
        Momenta of a previous run, to be inherited.

    Returns
    -------
    Y : array of shape (n_samples, n_components)
    kl : array of shape (n_iter,)
        KL divergence at each iteration.
    momenta : (array, array)
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if Y is None:
        Y = 1e-4 * np.random.default_rng(random_state).standard_normal((n, n_components))
    elif np.ndim(Y) == 0:
        U, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
        s = s[:n_components]
        Y = float(Y) / np.sqrt((s**2).sum()) * U[:, :n_components] * s
    else:
        Y = np.array(Y, dtype=float)
        if Y.shape[0] != n:
            raise ValueError("X and Y must have the same number of rows")

    dof = max(1.0, dof)
    M1, M2 = (np.zeros_like(Y), np.zeros_like(Y)) if momenta is None else momenta
    ee, ee_iter = exaggeration
    if ee_iter <= 1:
        ee_iter *= n_iter

    P = entropic_affinities(X, perplexity)
    logP = np.log(np.finfo(float).eps + P)
    np.fill_diagonal(logP, 0)

    b1, b2 = 0.9, 0.99
    kl = np.zeros(n_iter)

    def step(t):
        if accelerate:
            return (M1 / (1 - b1**t)) / (1e-4 + np.sqrt(M2 / (1 - b2**t)))
        return M1 / (1 - b1**t)

    for t in range(1, n_iter + 1):
        Ym = Y - step(t) if accelerate else Y  # Nesterov look-ahead
        A = 1 + _sq_distances(Ym) / dof
        S = A ** (-(dof + 1) / 2)
        np.fill_diagonal(S, 0)
        total = S.sum()
        logQ = -(dof + 1) / 2 * np.log(A) - np.log(total)
        kl[t - 1] = (P * (logP - logQ)).sum()

        alpha = ee if t <= ee_iter else 1.0
        F = (alpha * P - S / total) * S / dof
        scale = alpha * (P * S).sum(axis=0) if accelerate else np.full(n, alpha / n)
        G = 4 / scale[:, None] * (F.sum(axis=0)[:, None] * Ym - F.T @ Ym)

        M1 = b1 * M1 + (1 - b1) * G
        M2 = b2 * M2 + (1 - b2) * G**2
        Y = Y - step(t)
    return Y, kl, (M1, M2)
