"""Static, exact projections. The index only determines where the read comes from."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse as sp

from ._plan import plan


def _input(source, names, layer, copy):
    if hasattr(source, "var_names") and hasattr(source, "layers"):
        if getattr(source, "isbacked", False):
            raise TypeError("Backed AnnData is unsupported. Load a sparse matrix in memory.")
        if names is None:
            names = source.var_names
        source = source.X if layer is None else source.layers[layer]
    elif layer is not None:
        raise TypeError("layer requires an AnnData object")
    if not sp.issparse(source) or source.ndim != 2:
        raise TypeError("Expected a two-dimensional SciPy sparse matrix or sparse AnnData")
    if not copy and source.format != "csr":
        raise ValueError("copy=False requires canonical CSR input without explicit zeros")
    X = sp.csr_matrix(source, copy=copy)
    if copy:
        X.sum_duplicates()
        X.eliminate_zeros()
        X.sort_indices()
    elif not X.has_canonical_format or np.count_nonzero(X.data) != X.nnz:
        raise ValueError("copy=False requires canonical CSR input without explicit zeros")
    if names is not None:
        if isinstance(names, str):
            raise TypeError("columns must be a sequence of distinct strings")
        names = tuple(names)
        if len(names) != X.shape[1] or not all(isinstance(v, str) for v in names):
            raise ValueError("columns must contain one string per matrix column")
        if len(set(names)) != len(names):
            raise ValueError("Column names must be unique. Disambiguate before indexing.")
    return X, names


def _resolve(panel, n, lookup):
    if isinstance(panel, (str, Integral)):
        raise TypeError("Use a sequence of column IDs or names for each panel")
    ids = []
    for x in panel:
        if isinstance(x, str):
            if lookup is None:
                raise ValueError("Pass columns=... at fit time to use column names")
            if x not in lookup:
                raise KeyError(f"Unknown column {x!r}")
            x = lookup[x]
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral):
            raise TypeError("Column IDs must be integers or names")
        if x < 0 or x >= n:
            raise IndexError(f"Column {x} is outside [0, {n})")
        ids.append(x)
    return np.asarray(ids, dtype=np.intp)


def _fingerprint(X, names):
    digest = sha256(json.dumps([X.shape, names], ensure_ascii=True).encode())
    for arr in (X.indptr, X.indices, X.data):
        digest.update(str(arr.dtype).encode())
        digest.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return digest.hexdigest()


def _materialize(X, stop, cap):
    """Build CSC for the selected row ranges only. Scratch is bounded by chunks."""
    n, m = X.shape
    counts = np.zeros(m, dtype=np.int64)

    def parts():
        last = int(stop.max(initial=0))
        for start in range(0, last, 1024):
            end = min(last, start + 1024)
            a, b = X.indptr[start], X.indptr[end]
            rows = np.repeat(
                np.arange(start, end, dtype=X.indices.dtype), np.diff(X.indptr[start : end + 1])
            )
            cols = X.indices[a:b]
            mask = rows < stop[cols]
            yield rows[mask], cols[mask], X.data[a:b][mask]

    chunks = []
    used = 0
    for rows, cols, data in parts():
        used += len(data)
        if used > cap:
            raise ValueError("Reconstructed layout exceeds posting budget")
        counts += np.bincount(cols, minlength=m)
        if len(data):
            chunks.append((rows, cols, data))
    ptr = np.r_[0, np.cumsum(counts)].astype(X.indices.dtype)
    if not used:
        return sp.csc_matrix(X.shape, dtype=X.dtype)
    # Each chunk is in row order. A stable scatter keeps every list sorted.
    cells = np.empty(used, dtype=X.indices.dtype)
    values = np.empty(used, dtype=X.dtype)
    cursor = ptr[:-1].copy()
    for rows, cols, data in chunks:
        order = np.argsort(cols, kind="stable")
        ordered = cols[order]
        ids, starts, sizes = np.unique(ordered, return_index=True, return_counts=True)
        offsets = np.repeat(cursor[ids] - starts, sizes) + np.arange(len(order))
        cells[offsets] = rows[order]
        values[offsets] = data[order]
        cursor[ids] += sizes
    return sp.csc_matrix((values, cells, ptr), shape=(n, m), copy=False)


@dataclass(frozen=True)
class QueryCost:
    """Logical work for the distinct requested columns. Excludes output reshaping."""

    cutoff_row: int
    scanned_nnz: int
    gathered_nnz: int
    saved_fraction: float


class PanelIndex:
    """Static sparse index returned by fit() and load()."""

    def __init__(self, X, names, stop, stats):
        self._X = X
        self._names = names
        self._lookup = None if names is None else {v: i for i, v in enumerate(names)}
        self._stop = stop
        self._empty = np.bincount(X.indices, minlength=X.shape[1]) == 0
        self._extra = _materialize(X, stop, stats["budget_nnz"])
        self._info = stats
        self._info.update(
            index_nnz=int(self._extra.nnz),
            primary_nnz=int(X.nnz),
            layers=int(np.unique(stop[stop > 0]).size),
            extra_bytes=sum(
                a.nbytes
                for a in (
                    self._extra.indptr,
                    self._extra.data,
                    self._extra.indices,
                    stop,
                    self._empty,
                )
            ),
        )

    @property
    def shape(self):
        return self._X.shape

    @property
    def stats(self):
        """A copy of fit diagnostics. extra_bytes counts secondary NumPy buffers."""
        return deepcopy(self._info)

    @property
    def cutoffs(self):
        """Exclusive last stored row per column. Empty columns need no stored entries."""
        return self._stop.copy()

    def _resolve(self, panel):
        return _resolve(panel, self.shape[1], self._lookup)

    def _boundary(self, cols):
        return int(self._stop[cols[~self._empty[cols]]].min(initial=self.shape[0]))

    def _ranges(self, cols, end):
        x = self._extra
        for col in cols:
            a, b = x.indptr[col : col + 2]
            if self._stop[col] > end:
                b = a + np.searchsorted(x.indices[a:b], end)
            yield slice(a, b)

    def explain(self, columns):
        """Estimate a single projection's exact logical posting counts."""
        cols = np.unique(self._resolve(columns))
        end = self._boundary(cols)
        scanned = self._X.nnz - int(self._X.indptr[end])
        gathered = sum(int(sl.stop - sl.start) for sl in self._ranges(cols, end)) if end else 0
        saved = 1.0 - (scanned + gathered) / self._X.nnz if self._X.nnz else 0.0
        return QueryCost(end, int(scanned), gathered, float(saved))

    def _project(self, cols):
        X = self._X
        end = self._boundary(cols)
        if not len(cols):
            return sp.csr_matrix((X.shape[0], 0), dtype=X.dtype)
        if end == 0:
            return X[:, cols]
        x = self._extra
        ranges = list(self._ranges(cols, end))
        ptr = np.empty(len(cols) + 1, dtype=x.indptr.dtype)
        ptr[0] = 0
        np.cumsum([sl.stop - sl.start for sl in ranges], out=ptr[1:])
        top = sp.csc_matrix(
            (
                np.concatenate([x.data[sl] for sl in ranges]),
                np.concatenate([x.indices[sl] for sl in ranges]),
                ptr,
            ),
            shape=(end, len(cols)),
        ).tocsr()
        if end == X.shape[0]:
            return top
        a = X.indptr[end]
        suffix = sp.csr_matrix(
            (X.data[a:], X.indices[a:], X.indptr[end:] - a),
            shape=(X.shape[0] - end, X.shape[1]),
            copy=False,
        )
        return sp.vstack([top, suffix[:, cols]], format="csr")

    def query(self, columns):
        """Return CSR like X[:, columns], retaining the caller's order and repeats."""
        cols = self._resolve(columns)
        if len(cols) < 2 or (cols[1:] > cols[:-1]).all():
            return self._project(cols)
        union, inverse = np.unique(cols, return_inverse=True)
        return self._project(union)[:, inverse]

    def query_batch(self, panels):
        """Return (sorted unique integer IDs, CSR) for the union of a batch."""
        panels = [self._resolve(p) for p in panels]
        ids = np.unique(np.concatenate(panels)) if panels else np.array([], dtype=np.intp)
        return ids, self._project(ids)

    def save(self, path):
        """Write a JSON plan with a matrix fingerprint. No matrix entries are saved."""
        obj = {
            "format": "panelprefix-v1",
            "sha256": _fingerprint(self._X, self._names),
            "cutoffs": self._stop.tolist(),
            "stats": self.stats,
        }
        Path(path).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")


def fit(
    source,
    panels,
    *,
    budget=0.05,
    columns=None,
    layer=None,
    weights=None,
    batch_size=8,
    repeat=0.0,
    method="three",
    blocks=256,
    max_iter=320,
    tol=1e-4,
    backend="auto",
    copy=True,
):
    """Build a static secondary index on a sparse matrix or AnnData.

    panels is an iterable of nonempty column lists. weights supplies one or two
    nonnegative frequency vectors in panel order. budget caps the fraction of
    nonzeros duplicated. batch_size and repeat describe the planning workload.
    method is 'three', 'uniform', 'whole', or 'auto' for best modeled savings.
    copy=False borrows a canonical CSR matrix which must remain unchanged.
    """
    start = perf_counter()
    X, names = _input(source, columns, layer, copy)
    lookup = None if names is None else {v: i for i, v in enumerate(names)}
    panels = [_resolve(p, X.shape[1], lookup) for p in panels]
    stops, stats = plan(
        X,
        panels,
        budget=budget,
        method=method,
        weights=weights,
        batch_size=batch_size,
        repeat=repeat,
        blocks=blocks,
        max_iter=max_iter,
        tol=tol,
        backend=backend,
    )
    result = PanelIndex(X, names, stops, stats)
    result._info["build_seconds"] = perf_counter() - start
    return result


def load(source, path, *, columns=None, layer=None, copy=True):
    """Rebuild a saved layout on the identical matrix, without rerunning the optimizer."""
    X, names = _input(source, columns, layer, copy)
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("format") != "panelprefix-v1":
        raise ValueError("Unsupported plan format")
    if obj.get("sha256") != _fingerprint(X, names):
        raise ValueError("Matrix, column labels, order or dtype do not match saved plan")
    stops = np.asarray(obj.get("cutoffs"))
    if (
        stops.shape != (X.shape[1],)
        or stops.dtype.kind not in "iu"
        or (stops < 0).any()
        or (stops > X.shape[0]).any()
    ):
        raise ValueError("Invalid saved cutoffs")
    stats = obj.get("stats", {})
    budget = stats.get("budget_nnz") if isinstance(stats, dict) else None
    if type(budget) is not int or not 0 <= budget <= X.nnz:
        raise ValueError("Invalid saved cap")
    return PanelIndex(X, names, stops.astype(np.int64), stats)
