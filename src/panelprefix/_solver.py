"""Search for robust coverage and compress its chain using net savings."""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog, minimize_scalar


def phi(x, b, r):
    """Probability every request satisfies a property of marginal probability x."""
    return x * (r + (1 - r) * x) ** (b - 1)


def minimum(fn, b, r):
    ts = [0.0, 1.0]
    if b > 1 and r < 1:
        ts.append(
            minimize_scalar(fn, method="bounded", bounds=(0.0, 1.0), options={"xatol": 1e-10}).x
        )
    t = min(ts, key=fn)
    return float(fn(t)), t


def worst(y, P, b, r):
    perm = np.argsort(-y, kind="stable")
    d = -np.diff(np.r_[y[perm], 0.0])
    ca, cb = P[:, perm].cumsum(axis=1)
    return minimum(lambda t: d @ phi(t * ca + (1 - t) * cb, b, r), b, r)


def cut(y, p, b, r):
    perm = np.argsort(-y, kind="stable")
    a = np.zeros_like(p)
    a[perm] = np.diff(np.r_[0.0, phi(p[perm].cumsum(), b, r)])
    return a


class _SearchLP:
    """Small master LP. Retain the simplex basis when highspy is installed."""

    def __init__(self, n, backend):
        self.cost = np.r_[np.zeros(n), -1.0]
        self.rows = []
        self.rhs = []
        self.h = None
        if backend != "scipy":
            try:
                import highspy
            except ImportError:
                if backend == "highspy":
                    raise ImportError("Install panelprefix[fast] to select highspy.") from None
            else:
                h = highspy.Highs()
                h.setOptionValue("output_flag", False)
                h.setOptionValue("primal_feasibility_tolerance", 1e-8)
                h.setOptionValue("dual_feasibility_tolerance", 1e-8)
                h.addCols(n + 1, self.cost, np.zeros(n + 1), np.ones(n + 1), 0, [], [], [])
                self.h = h
                self.optimal = highspy.HighsModelStatus.kOptimal

    def add(self, row, limit):
        if self.h is None:
            self.rows.append(row)
            self.rhs.append(limit)
        else:
            self.h.addRow(-np.inf, limit, len(row), np.arange(len(row), dtype=np.int32), row)

    def solve(self):
        if self.h is not None:
            self.h.run()
            if self.h.getModelStatus() != self.optimal:
                raise RuntimeError(f"Coverage LP failed: {self.h.getModelStatus()}")
            return np.array(self.h.getSolution().col_value)
        out = linprog(
            self.cost,
            A_ub=np.array(self.rows),
            b_ub=self.rhs,
            bounds=(0, 1),
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8},
        )
        if not out.success:
            raise RuntimeError(f"Coverage LP failed: {out.message}")
        return out.x


def search(w, A, P, B, b, r, limit, tol, backend):
    n, m = A.shape
    i, j = np.nonzero(A)
    master = _SearchLP(n, backend)

    def add(y, ts):
        order = np.argsort(-y, kind="stable")
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        first = np.full(m, n, dtype=int)
        np.minimum.at(first, j, rank[i])
        costs = np.bincount(order[first], weights=w / B, minlength=n)
        for t in ts:
            master.add(np.r_[-cut(y, t * P[0] + (1 - t) * P[1], b, r), 1.0], 0.0)
        master.add(np.r_[costs, 0.0], 1.0)
        return costs

    sol = np.full(n, min(1.0, B / w.sum()))
    best = worst(sol, P, b, r)[0]
    add(P.mean(0) / np.maximum(A @ w, 1.0), [0.0, 0.5, 1.0])
    for it in range(1, limit + 1):
        result = master.solve()
        ub = result[-1]
        y = np.clip(result[:-1], 0, 1)
        value, t = worst(y, P, b, r)
        costs = add(y, [t])
        scale = max(1.0, costs @ y)
        value /= scale
        if value > best:
            best = value
            sol = y / scale
        if ub - best < tol:
            break
    return sol, {
        "solver": "highspy" if master.h is not None else "scipy",
        "iterations": it,
        "coverage_gap": float(max(0.0, ub - best)),
    }


def compress(y, A, w, P, B, b, r):
    """Retain at most three positive intervals using a derivative equality."""
    i, j = np.nonzero(A)
    x = np.zeros(len(w))
    np.maximum.at(x, j, y[i])
    x = np.clip(x, 0.0, 1.0)
    x *= min(1.0, B / max(1e-20, x @ w))
    levels = np.unique(x[x > 0])
    if not len(levels):
        return np.zeros_like(y)
    X = x[None, :] >= levels[:, None]
    d = np.diff(np.r_[0.0, levels])
    cost = X @ w
    H = (sp.csr_matrix(A) @ (~X).T.astype(float)).T < 0.5

    def coeff(p):
        z = p * H
        h = z.sum(1, keepdims=True)
        return np.column_stack([h, np.maximum(0.0, h - (sp.csr_matrix(A.T) @ z.T).T)])

    a, e = map(coeff, P)
    weights = np.column_stack(
        [
            np.full(len(levels), max(0.0, 1.0 - w.sum())),
            np.broadcast_to(w, (len(levels), len(w))),
        ]
    )

    def vals(t):
        return np.sum(weights * phi(t * a + (1 - t) * e, b, r), axis=1)

    before, t = minimum(lambda t: vals(t) @ d, b, r)
    q = t * a + (1 - t) * e
    f = r + (1 - r) * q
    deriv = np.ones_like(f) if b == 1 else f ** (b - 1) + (b - 1) * q * (1 - r) * f ** (b - 2)
    der = (weights * deriv * (a - e)).sum(axis=1)
    ans = linprog(
        -vals(t),
        A_ub=np.array([np.ones(len(levels)), cost / B]),
        b_ub=[1.0, 1.0],
        A_eq=der[None, :],
        b_eq=[der @ d],
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not ans.success:
        raise RuntimeError(f"Compression LP failed: {ans.message}")
    z = np.where(ans.x > 1.0e-9, ans.x, 0.0)
    after, _ = minimum(lambda u: vals(u) @ z, b, r)
    if after < before - 1e-6 or np.count_nonzero(z) > 3:
        raise RuntimeError("Numerical compression check failed. Try method='uniform'.")
    return z @ H


def whole(w, A, P, B):
    """Paper baseline: eleven incremental greedy orders plus the LP ordering."""
    n, m = A.shape
    i, j = np.nonzero(A)
    k = len(i)
    edge = sp.coo_matrix(
        (
            np.tile([-1.0, 1.0], k),
            (np.repeat(np.arange(k), 2), np.stack([j, m + i], 1).ravel()),
        ),
        shape=(k, m + n + 1),
    )
    constraints = sp.vstack(
        [
            edge,
            sp.csr_matrix(np.r_[w / B, np.zeros(n + 1)][None, :]),
            sp.hstack([sp.csr_matrix((2, m)), -sp.csr_matrix(P), np.ones((2, 1))]),
        ],
        format="csr",
    )
    res = linprog(
        np.r_[np.zeros(n + m), -1],
        A_ub=constraints,
        b_ub=np.r_[np.zeros(k), 1, 0, 0],
        bounds=(0, 1),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Whole-column LP failed: {res.message}")
    y = res.x[m : m + n]
    rows = [np.flatnonzero(a) for a in A]

    def greedy(price, order=None):
        s = np.zeros(m, bool)
        left = B
        rem = A @ w
        for ix in range(n):
            if order is None:
                avail = (rem > 0) & (rem <= left)
                if not np.any(avail):
                    break
                q = np.argmax(np.where(avail, price / np.maximum(1, rem), -1.0))
            else:
                q = order[ix]
            if rem[q] > left or rem[q] == 0:
                continue
            add = rows[q][~s[rows[q]]]
            left -= int(rem[q])
            s[add] = True
            rem -= A[:, add] @ w[add]
        return s

    pool = [greedy(t * P[0] + (1 - t) * P[1]) for t in np.linspace(0, 1, 11)]
    mean = P.mean(axis=0)
    pool.append(greedy(mean, np.lexsort((-mean / np.maximum(1, A @ w), -np.round(y, 8)))))

    def score(s):
        hit = A @ (1.0 - s) < 0.5
        return min(P @ hit), mean @ hit, -w @ s

    return max(pool, key=score)
