"""Map requests to column groups and enforce the cap on actual CSR entries."""

from collections import defaultdict
from itertools import pairwise
from numbers import Integral, Real

import numpy as np
from scipy import sparse as sp

from ._solver import compress, minimum, phi, search, whole


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return float(value)


def demand(weights, n):
    if weights is None:
        return np.full((2, n), 1.0 / n)
    p = np.asarray(weights, dtype=float)
    if p.shape == (n,):
        p = np.stack([p, p])
    if p.shape != (2, n) or not np.isfinite(p).all() or (p < 0).any() or (p.max(1) <= 0).any():
        raise ValueError(
            f"weights must be ({n},) or (2, {n}), finite and nonnegative with positive row sums"
        )
    # Preserve caller-supplied probability vectors. Re-normalizing an already
    # normalized row can change LP tie breaking by one machine unit.
    if p.max() <= 1 and np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-14):
        return p
    p = p / p.max(axis=1, keepdims=True)
    return p / p.sum(axis=1, keepdims=True)


def _groups(panels, counts):
    incidence = defaultdict(list)
    for q, cols in enumerate(panels):
        for col in np.unique(cols):
            if counts[col]:
                incidence[col].append(q)
    by = defaultdict(list)
    for col, rows in incidence.items():
        by[tuple(rows)].append(col)
    groups = list(by.values())
    A = np.zeros((len(panels), len(groups)))
    for j, rows in enumerate(by):
        A[list(rows), j] = 1
    return groups, A


def _boundaries(X, groups, num):
    n = X.shape[0]
    num = min(n, num)
    edges = np.searchsorted(X.indptr, np.linspace(0, X.nnz, num + 1))
    edges[-1] = n
    ptr = X.indptr[edges]
    labels = np.full(X.shape[1], len(groups), dtype=np.intp)
    for k, g in enumerate(groups):
        labels[g] = k
    counts = np.zeros((len(groups), num + 1), dtype=np.int64)
    for k, (lo, hi) in enumerate(pairwise(ptr), 1):
        counts[:, k] = np.bincount(labels[X.indices[lo:hi]], minlength=len(groups) + 1)[:-1]
    np.cumsum(counts, axis=1, out=counts)
    return edges, counts, np.diff(ptr).astype(np.int64)


def _realize(y, A, D, B):
    i, j = np.nonzero(A)
    x = np.zeros(A.shape[1])
    np.maximum.at(x, j, y[i])
    blocks = D.shape[1] - 1

    def pack(t):
        return np.floor(np.minimum(1.0, t * x) * blocks + 1e-10).astype(np.intp)

    def valid(s):
        return D[np.arange(len(s)), s].sum() <= B

    lo, hi = 0.0, 1.0
    while valid(pack(hi)) and hi < 1e6:
        lo, hi = hi, 2 * hi
    for _ in range(34):
        mid = (lo + hi) * 0.5
        if valid(pack(mid)):
            lo = mid
        else:
            hi = mid
    return pack(lo)


def _score(A, D, lengths, stops, P, b, r):
    """Worst expected avoided work, subtracting all distinct gathered lists."""
    i, j = np.nonzero(A)
    q = np.full(len(A), len(lengths), int)
    np.minimum.at(q, i, stops[j])
    ends = np.unique(q[q > 0])
    if not len(ends):
        return 0.0
    starts = np.r_[0, ends[:-1]]
    mass = np.r_[0, lengths.cumsum()]
    total = (mass[ends] - mass[starts]) / mass[-1]
    dg = (D[:, ends] - D[:, starts]).T / mass[-1]
    mask = q[None, :] >= ends[:, None]
    w = np.column_stack([np.maximum(0, total - dg.sum(axis=1)), dg])
    At = sp.csr_matrix(A.T)

    def coeff(p):
        active = mask * p
        h = active.sum(axis=1, keepdims=True)
        return np.column_stack([h, np.maximum(0.0, h - (At @ active.T).T)])

    a, e = map(coeff, P)
    return minimum(lambda t: np.sum(w * phi(t * a + (1 - t) * e, b, r)), b, r)[0]


def plan(
    X, panels, *, budget, method, weights, batch_size, repeat, blocks, max_iter, tol, backend
):
    if not panels or any(not len(p) for p in panels):
        raise ValueError("provide at least one panel, with at least one column per panel")
    if method not in ("three", "uniform", "whole", "auto"):
        raise ValueError("method must be three, uniform, whole or auto")
    if backend not in ("auto", "highspy", "scipy"):
        raise ValueError("backend must be auto, highspy or scipy")
    B = int(fraction(budget, "budget") * X.nnz)
    b = integer(batch_size, "batch_size")
    r = fraction(repeat, "repeat")
    blocks = integer(blocks, "blocks")
    limit = integer(max_iter, "max_iter")
    if not fraction(tol, "tol"):
        raise ValueError("tol must be positive")
    P = demand(weights, len(panels))
    counts = np.bincount(X.indices, minlength=X.shape[1])
    groups, A = _groups(panels, counts)
    stats = {
        "budget_nnz": B,
        "batch_size": b,
        "repeat": r,
        "solver": None,
        "iterations": 0,
        "coverage_gap": None,
        "scores": {},
        "method": method,
    }
    stop = np.zeros(X.shape[1], dtype=np.int64)
    if X.nnz == 0 or not groups:
        return stop, stats
    edges, D, lengths = _boundaries(X, groups, blocks)
    w = D[:, -1]
    candidates = {}
    if method in ("uniform", "auto"):
        candidates["uniform"] = _realize(np.ones(len(A)), A, D, B)
    if method in ("whole", "auto"):
        candidates["whole"] = (
            whole(w, A, P, B).astype(int) * len(lengths)
            if 0 < B < w.sum()
            else np.full(len(w), len(lengths) if B >= w.sum() else 0)
        )
    if method in ("three", "auto"):
        y = np.ones(len(A))
        if 0 < B < w.sum():
            y, info = search(w, A, P, B, b, r, limit, tol, backend)
            stats.update(info)
            y = compress(y, A, w / X.nnz, P, B / X.nnz, b, r)
        candidates["three"] = _realize(y, A, D, B)
    if B == 0:
        candidates = {key: np.zeros_like(v) for key, v in candidates.items()}
    for key, d in candidates.items():
        stats["scores"][key] = _score(A, D, lengths, d, P, b, r)
    chosen = max(candidates, key=stats["scores"].get)
    stats["method"] = chosen
    for g, k in zip(groups, candidates[chosen]):
        stop[g] = edges[k]
    return stop, stats
