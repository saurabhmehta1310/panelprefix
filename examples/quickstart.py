"""Offline example. Run with python examples/quickstart.py."""

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from scipy import sparse

import panelprefix as pp


def main():
    # Synthetic numeric matrix with 6,000 rows and 160 columns.
    X = sparse.random(6000, 160, density=0.08, random_state=42, format="csr")
    panels = [[0, 1, 2], [2, 4, 6], [0, 6], [6, 7, 8, 9], [11, 12], [3, 5, 10]]
    demand = [[50, 20, 10, 10, 5, 5], [5, 10, 5, 10, 20, 50]]
    args = dict(budget=0.05, batch_size=2, weights=demand)
    ix = pp.fit(X, panels, **args)
    print("Fit:", ix.stats)
    cols, out = ix.query_batch([panels[0], panels[1]])
    print("Batch:", cols.tolist(), out.shape, ix.explain(cols))
    assert (out != X[:, cols]).nnz == 0
    with TemporaryDirectory() as folder:
        file = Path(folder) / "plan.json"
        ix.save(file)
        restored = pp.load(X, file)
        np.testing.assert_array_equal(restored.cutoffs, ix.cutoffs)
    # A trace item is the union of a batch, in the order used by your application.
    trace = [[0, 1, 2, 4, 6], [6, 7, 8, 9, 11, 12], [0, 3, 5, 6, 10], [1, 2, 13]]
    for row in pp.compare(X, panels, trace, full=True, **args):
        print(
            f"{row['method']:>8}  {row['trace_ms']:8.3f} ms  {row['extra_bytes']:8,d} extra bytes"
        )


if __name__ == "__main__":
    main()
