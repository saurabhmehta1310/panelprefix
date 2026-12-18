"""Synthetic AnnData example. No downloads or patient data."""

import anndata as ad
from scipy import sparse
import panelprefix as pp


def main():
    X = sparse.random(2500, 120, format="csr", density=0.09, random_state=7)
    obj = ad.AnnData(X)
    obj.var_names = [f"feature_{i}" for i in range(obj.n_vars)]
    panels = [
        ["feature_0", "feature_3"],
        ["feature_3", "feature_8"],
        ["feature_5", "feature_7"],
    ]
    index = pp.fit(obj, panels, batch_size=2, budget=0.025)
    ids, values = index.query_batch(panels[:2])
    print("Selected:", obj.var_names[ids].tolist(), values.shape)
    assert (values != obj.X[:, ids]).nnz == 0
    single = index.query(["feature_8", "feature_0"])
    assert (single != obj.X[:, [8, 0]]).nnz == 0


if __name__ == "__main__":
    main()
