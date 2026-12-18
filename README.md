# PanelPrefix

**Select overlapping column panels from a sparse matrix under a storage budget.**

Suppose your primary matrix is organized by cell. You regularly request a few gene sets, but a second full copy organized by gene would use too much memory. PanelPrefix stores selected column lists only up to chosen row boundaries. A batch gathers its shared indexed prefix and scans the remaining rows once. Results are ordinary SciPy CSR matrices.

Version 0.1.0 is an alpha research release. Python 3.10+ is targeted. The core uses NumPy and SciPy. No network service, raw biological data or credentials are needed to run the examples.

## Install

Use a checkout of this repository for the examples and the research archive. In a standalone PyPI installation only the Python package is installed.

From the extracted project folder, with Python and pip available, run the following commands.

```bash
python -m pip install .
python examples/quickstart.py
```

For a prebuilt wheel, run this from the directory containing the wheel.

```bash
python -m pip install ./panelprefix-0.1.0-py3-none-any.whl
```

For AnnData and the optional incremental LP solver, run the following in the extracted project folder.

```bash
python -m pip install ".[singlecell,fast]"
python examples/anndata_demo.py
```

## Use a sparse matrix

```python
from scipy import sparse
import panelprefix as pp

X = sparse.random(6000, 160, density=0.08, format="csr", random_state=42)
panels = [[0, 1, 2], [2, 4, 6], [0, 6], [6, 7, 8, 9], [11, 12], [3, 5, 10]]
index = pp.fit(X, panels, budget=0.05, batch_size=2)

# Preserve requested order and duplicates.
subset = index.query([6, 2, 6])
assert (subset != X[:, [6, 2, 6]]).nnz == 0

# Return one result per distinct column in the batch.
ids, values = index.query_batch(panels[:2])
print(ids)  # [0 1 2 4 6]
assert (values != X[:, ids]).nnz == 0
print(index.explain(ids))
print(index.stats)
```

## Use an existing AnnData object

Pass an in-memory AnnData object with sparse X and unique var_names. The following example uses the first three feature names from your object. Set layer to select a stored sparse layer instead.

```python
a, b, c = adata.var_names[:3]
panels = [[a, b], [b, c]]
index = pp.fit(adata, panels, budget=0.05, batch_size=2)
ids, block = index.query_batch(panels)
print(adata.var_names[ids], block.shape)
```

PanelPrefix does not change the original AnnData object. A query returns numerical values without annotations. Unknown names raise KeyError. Columns that exist but were never indexed remain available through the primary matrix.

## Fit for your workload

Record which panels are requested in two periods or by two user groups. Supply a vector of counts for each group in panel order. Each vector is normalized separately. For the six panels in the first example, one possible fit is below.

```python
weights = [[50, 20, 10, 10, 5, 5], [5, 10, 5, 10, 20, 50]]
index = pp.fit(X, panels, weights=weights, batch_size=2, budget=0.05, method="auto")
print(index.stats["method"], index.stats["scores"])
index.save("example.plan.json")
restored = pp.load(X, "example.plan.json")
```

Only the plan, diagnostics and fingerprint are saved. Reopening verifies the original matrix and column order and rebuilds the selected lists without solving the LP again. Keep the original data. Use a new fit after any update.

## Check whether the index helps

A trace is a sequence of column lists. For a batched service, each list should be one batch's distinct union. Use held-out requests and compare elapsed time as well as bytes. The example optionally builds a complete CSC copy for context.

```python
trace = [[0, 1, 2, 4, 6], [6, 7, 8, 9, 11, 12], [0, 3, 5, 6, 10]]
report = pp.compare(X, panels, trace, trials=3, full=True, budget=0.05, batch_size=2)
for row in report:
    print(row["method"], row["trace_ms"], row["extra_bytes"])
```

Every timed result is checked against direct CSR slicing. The compiled C++ and DuckDB results in the paper do not predict Python speed. For small jobs, plain slicing may be faster. A full CSC copy is a useful alternative when memory permits. The comparison function builds all selected indexes together, so benchmark on a machine with room for those copies.

## Choose a method

| Method | Rationale |
|---|---|
| three | Fit a candidate and compress it to at most three positive row cutoffs. Default. |
| uniform | One common prefix for the requested catalogue. No LP required. |
| whole | Only full columns, selected by the paper's candidate pool. |
| auto | Fit all three and select the largest modeled worst-mixture saving. This choice does not optimize wall time. |

The budget is a fraction of canonical nonzero entries. Metadata, temporary solver arrays, the primary snapshot and output allocations use additional memory. A 5% posting cap can cost more than 5% in bytes. For memory-sensitive applications see [the API notes](https://github.com/saurabhmehta1310/panelprefix/blob/v0.1.0/docs/API.md). The optimality result in the manuscript assumes homogeneous column density across rows. Physical placement and chain selection are heuristics.

## Learn, verify and cite

The [research archive](https://github.com/saurabhmehta1310/panelprefix/tree/v0.1.0/research) contains the proof check, fit snapshots, raw timings, data checksums and instructions for recreating the experiment. Under the five-percent posting cap, 18 seed-2000 layouts matched the reference cutoffs. All 432 tested batch outputs matched independent CSC projections. This is a correctness check. Compare elapsed time on your own data.

- [Notebook walkthrough](https://github.com/saurabhmehta1310/panelprefix/blob/v0.1.0/examples/walkthrough.ipynb) covers a complete fit, queries, saved plans and a local benchmark.
- [API and memory notes](https://github.com/saurabhmehta1310/panelprefix/blob/v0.1.0/docs/API.md) describes assumptions and options.
- [Validation](https://github.com/saurabhmehta1310/panelprefix/blob/v0.1.0/docs/validation.md) explains the research comparison and environment.
- [Citation metadata](https://github.com/saurabhmehta1310/panelprefix/blob/v0.1.0/CITATION.cff) records this software version. Cite the specific version you ran. The related paper is a working manuscript.

Run the tests with `python -m pip install ".[test]"` and `python -m pytest -q`. Optional integration tests require the corresponding extras. The software is licensed under MIT. Third-party input datasets retain their own terms.
