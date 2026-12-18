"""Benchmark exact queries on a trace with randomized execution order."""

from time import perf_counter

import numpy as np

from ._plan import integer
from .index import _input, _resolve, fit


def compare(
    source,
    panels,
    trace,
    *,
    trials=3,
    seed=2026,
    methods=("whole", "uniform", "three"),
    full=False,
    columns=None,
    layer=None,
    **options,
):
    """Compare a sequence of held-out projections with direct CSR slicing.

    Each trace item is one list of columns, possibly the union of several
    requests. Build time is separate. Exact sparse equality is checked outside
    the timer. Returns one dictionary per implementation, including CSR.
    full=True also times a complete CSC copy and conversion of outputs to CSR.
    """
    trials = integer(trials, "trials")
    X, names = _input(source, columns, layer, True)
    panels = [list(q) for q in panels]
    lookup = None if names is None else {v: i for i, v in enumerate(names)}
    queries = [_resolve(q, X.shape[1], lookup) for q in trace]
    if not queries:
        raise ValueError("trace must contain at least one projection")
    if "copy" in options:
        raise ValueError("compare shares a single canonical CSR snapshot")
    if isinstance(methods, str):
        raise TypeError("methods must be a sequence of method names")
    indexes = {
        k: fit(X, panels, columns=names, method=k, copy=False, **options) for k in methods
    }
    labels = ["csr", *indexes]
    if full:
        start = perf_counter()
        csc = X.tocsc()
        csc_time = perf_counter() - start
        labels.append("csc")
    rng = np.random.default_rng(seed)
    times = {k: np.zeros((len(queries), trials)) for k in labels}

    def run(k, q):
        if k == "csr":
            return X[:, q]
        if k == "csc":
            return csc[:, q].tocsr()
        return indexes[k].query(q)

    for k in labels:
        run(k, queries[0])
    for i, q in enumerate(queries):
        ref = X[:, q].sorted_indices()
        for trial in range(trials):
            for pos in rng.permutation(len(labels)):
                key = labels[pos]
                start = perf_counter()
                result = run(key, q)
                times[key][i, trial] = perf_counter() - start
                result.sort_indices()
                if (
                    result.shape != ref.shape
                    or result.dtype != ref.dtype
                    or not np.array_equal(result.indptr, ref.indptr)
                    or not np.array_equal(result.indices, ref.indices)
                    or not np.array_equal(result.data, ref.data, equal_nan=True)
                ):
                    raise RuntimeError(f"Output mismatch for {key} at trace item {i}")
    report = []
    for k in labels:
        stats = indexes[k].stats if k in indexes else {}
        if k == "csc":
            stats = {
                "build_seconds": csc_time,
                "extra_bytes": sum(a.nbytes for a in (csc.data, csc.indices, csc.indptr)),
            }
        saved = (
            np.mean([indexes[k].explain(q).saved_fraction for q in queries])
            if k in indexes
            else 0.0
        )
        if k == "csc" and X.nnz:
            lengths = np.diff(csc.indptr)
            saved = np.mean([1 - lengths[np.unique(q)].sum() / X.nnz for q in queries])
        report.append(
            {
                "method": k,
                "trace_ms": float(1000 * np.median(times[k], axis=1).sum()),
                "build_ms": 1000 * stats.get("build_seconds", 0.0),
                "extra_bytes": stats.get("extra_bytes", 0),
                "mean_saved_fraction": float(saved),
                "verified": len(queries) * trials,
            }
        )
    return report
