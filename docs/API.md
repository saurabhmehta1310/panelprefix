# API and operating limits

## pp.fit(source, panels, **options)

Use a two-dimensional SciPy sparse matrix, sparse array or in-memory AnnData object with a sparse X or layer. Plain data frames, dense arrays and backed AnnData are unsupported. The first axis is rows and the second is features. Pass at least one nonempty panel. Duplicate IDs within a planning panel are ignored, and separate panel entries can represent the same feature set.

| Keyword | Default | Meaning |
|---|---|---|
| columns | None | Unique string labels in column order. For AnnData, defaults to var_names. |
| layer | None | Read an AnnData layer instead of X. |
| weights | None | Uniform panel popularity, one count vector or two count vectors. Each row is nonnegative, finite and has positive mass. |
| batch_size | 8 | Number of requests per batch during planning. Real queries may differ. |
| repeat | 0 | Probability that the next request repeats the last. A fresh draw may also coincide. |
| budget | 0.05 | Integer cap is floor(budget times the canonical nonzero count). Range 0 through 1. |
| method | three | three, uniform, whole or auto. See README. |
| blocks | 256 | Number of approximate equal-posting intervals, capped at the row count. No row is split. |
| max_iter | 320 | Limit for coverage-search LP iterations. |
| tol | 0.0001 | Absolute stopping tolerance on homogeneous scan coverage. |
| backend | auto | highspy if installed, otherwise scipy. Both support explicit selection. |
| copy | True | Snapshot the primary in CSR, add duplicate coordinates, remove explicit zeros and sort. False borrows canonical zero-free CSR. **Never mutate a borrowed matrix or its arrays.** |

The search builds one incidence group for columns appearing in identical sets of planning panels. Its allocation problem can be large when many panels have unique combinations. It uses dense panel-by-group and group-by-block arrays, plus LP workspace. Start with a manageable catalogue of common panels and use representative held-out traces. Materialization constructs selected postings in row chunks. Temporary memory can exceed the posting cap. A borrowed CSR snapshot avoids duplicating the primary. For a frequently updated matrix, rebuilding costs may outweigh the gain.

## Querying

- index.query(columns) returns a CSR matrix in requested order including repeats. Provide a sequence, even for one column. IDs are zero-based nonnegative integers or exact string labels. Empty selections are allowed.
- index.query_batch(panels) returns a pair of sorted unique integer column IDs and CSR results. Each column is emitted once. Pass panels as lists of IDs or labels. To restore separate numeric requests, compute positions with numpy.searchsorted(ids, requested_ids) and select those columns from the union.
- index.explain(columns) returns a QueryCost for a single projection. cutoff_row is the exclusive prefix boundary. scanned_nnz counts primary suffix entries. gathered_nnz counts distinct requested prefix entries. saved_fraction is one minus the sum of those counts divided by the primary nonzero count. An empty primary scores zero. Logical work ignores binary searches, reshaping, allocation and cache misses.
- index.cutoffs returns an independent copy. The row boundary is exclusive. Structurally empty columns never require scanning.
- index.stats includes the selected method, layers, budget_nnz, index_nnz, primary_nnz, extra_bytes, build_seconds, solver, iterations, coverage_gap and scores. extra_bytes covers the CSC arrays, cutoffs and empty-column mask. It excludes Python objects, labels, the primary snapshot and transient allocations. A plan selected without running the coverage solver has no coverage_gap. A positive gap near the iteration limit signals an approximate search. It is not a bound on wall time or physical performance. A matrix with no requested postings has no fitted scores.
- index.save(path) writes a JSON plan. pp.load(source, path, columns=None, layer=None, copy=True) checks the fingerprint of the canonical CSR data, shape, labels and dtypes before rebuilding. It preserves the recorded fit diagnostics, including the original build time. Never load an untrusted plan. Fingerprints detect mismatches and do not authenticate files.

## Comparing implementations

pp.compare(source, panels, trace, trials=3, seed=2026, methods=("whole", "uniform", "three"), full=False, **fit_options) accepts the planning options other than copy and method. It canonicalizes one shared primary. Each trace item is one projection, such as the distinct columns requested in one batch. Include full=True for the complete CSC comparator. All outputs are CSR. Comparison mechanics are as follows.

1. Build each index separately and warm every path on one projection.
2. Randomize method order within each projection and trial. Timers include projection and CSR construction. For the indexed paths they include public API overhead. Names in the trace are resolved to numeric positions before timing.
3. Compare shapes, dtypes, sorted indices and values with direct CSR slices. Errors stop the benchmark.
4. Sum median trial times per projection. The returned dictionaries give trace_ms, build_ms, extra_bytes, verified result counts and mean_saved_fraction. The latter is a logical metric. Test your own workload before relying on this method for a speed improvement.
