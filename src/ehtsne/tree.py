"""Balanced space-partitioning binary tree (counterpart of binatree.m)."""

from dataclasses import dataclass

import numpy as np

_TIE = 1e-9  # relative tolerance to detect equidistant candidates


@dataclass
class TreeLevel:
    """All branches of one tree level.

    Branch ``b`` holds the points ``order[offsets[b]:offsets[b + 1]]`` and its
    children on the next level are branches ``2 * b`` and ``2 * b + 1``.
    """

    order: np.ndarray
    offsets: np.ndarray
    prototypes: np.ndarray

    def __len__(self):
        return len(self.prototypes)

    def branch(self, b):
        return self.order[self.offsets[b] : self.offsets[b + 1]]


@dataclass
class BinaryTree:
    """``levels[k]`` has ``2**k`` branches; the last level holds the leaves."""

    levels: list
    kind: str

    @property
    def depth(self):
        return len(self.levels) - 1

    @property
    def leaves(self):
        return self.levels[-1]


def _first_min(d, seg, offsets):
    """Position of the first minimum of ``d`` in each segment."""
    low = np.minimum.reduceat(d, offsets[:-1])
    pos = np.flatnonzero(d <= low[seg] * (1 + _TIE))
    return pos[np.unique(seg[pos], return_index=True)[1]]


def _first_max(d, seg, offsets):
    """Position of the first maximum of ``d`` in each segment."""
    top = np.maximum.reduceat(d, offsets[:-1])
    pos = np.flatnonzero(d >= top[seg] * (1 - _TIE))
    return pos[np.unique(seg[pos], return_index=True)[1]]


def binatree(X, kind="kd"):
    """Split ``X`` recursively into two halves, down to 1 or 2 points per leaf.

    In each branch, the vantage point is the point farthest from the prototype
    (the point closest to the branch average). Points are split at the median
    distance to the vantage point.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
    kind : {"kd", "vp"}
        Distances along the coordinate with the largest variance in the branch
        ("kd", as in the Matlab code) or along all coordinates ("vp").

    Returns
    -------
    BinaryTree
    """
    if kind not in ("kd", "vp"):
        raise ValueError(f"kind must be 'kd' or 'vp', got {kind!r}")
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n < 1:
        raise ValueError("X is empty")
    depth = int(n).bit_length() - 1  # floor(log2(n))

    order = np.arange(n)
    offsets = np.array([0, n])
    levels = []
    for k in range(depth + 1):
        # all branches of the level are processed at once
        sizes = np.diff(offsets)
        seg = np.repeat(np.arange(len(sizes)), sizes)
        Xo = X[order]
        mean = np.add.reduceat(Xo, offsets[:-1], axis=0) / sizes[:, None]
        sq = (Xo - mean[seg]) ** 2
        center = _first_min(sq.sum(axis=1), seg, offsets)
        levels.append(TreeLevel(order, offsets, order[center]))
        if k == depth:
            break

        if kind == "kd":
            var = np.add.reduceat(sq, offsets[:-1], axis=0)
            Z = Xo[np.arange(n), var.argmax(axis=1)[seg]][:, None]
        else:
            Z = Xo
        vantage = _first_max(((Z - Z[center][seg]) ** 2).sum(axis=1), seg, offsets)
        d = ((Z - Z[vantage][seg]) ** 2).sum(axis=1)

        # median split: the left branch takes the ceil(size / 2) closest points
        rank = np.lexsort((d, seg))
        half = (sizes + 1) // 2
        right = np.arange(n) - offsets[seg] >= half[seg]
        child = 2 * seg + right
        order = order[rank]
        order = order[np.lexsort((order, child))]
        offsets = np.zeros(2 * len(sizes) + 1, dtype=int)
        offsets[1:-1:2] = levels[-1].offsets[:-1] + half
        offsets[2::2] = levels[-1].offsets[1:]
    return BinaryTree(levels, kind)
