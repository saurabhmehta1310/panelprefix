import json
import itertools

import numpy as np
import pytest
from scipy import sparse as sp

import panelprefix as pp


def sample():
    return sp.random(150, 24, density=0.19, format="csr", random_state=20)


def check(index, X, cols):
    ref = X[:, cols].toarray()
    actual = index.query(cols)
    assert sp.isspmatrix_csr(actual)
    assert actual.dtype == X.dtype
    np.testing.assert_array_equal(actual.toarray(), ref)
    info = index.explain(cols)
    k = info.cutoff_row
    assert 0 <= k <= X.shape[0]
    assert info.scanned_nnz == X[k:].nnz
    assert info.gathered_nnz == X[:k, np.unique(cols).astype(int)].nnz
    assert 0 <= info.saved_fraction <= 1


@pytest.mark.parametrize("method", ["whole", "uniform", "three", "auto"])
@pytest.mark.parametrize("cap", [0.0, 0.08, 0.2, 1.0])
def test_profiles(method, cap):
    X = sample()
    panels = [[3, 9, 1], [1, 2, 5], [1], [12, 13]]
    ix = pp.fit(
        X,
        panels,
        budget=cap,
        weights=[[1, 3, 2, 9], [4, 1, 8, 1]],
        repeat=0.5,
        method=method,
        backend="scipy",
    )
    assert ix.stats["index_nnz"] <= cap * X.nnz
    assert ix.stats["layers"] <= 3
    if method == "auto":
        assert ix.stats["scores"][ix.stats["method"]] == max(ix.stats["scores"].values())
    for cols in [[], [1], [1, 2, 5, 1], [3, 9, 1], [22, 2, 4], list(range(24))]:
        check(ix, X, cols)
    cols, out = ix.query_batch(panels)
    assert cols.tolist() == [1, 2, 3, 5, 9, 12, 13]
    np.testing.assert_array_equal(out.toarray(), X[:, cols].toarray())
    assert ix.query_batch([])[1].shape == (150, 0)


def test_names_copy_and_persistence(tmp_path):
    X = sample()
    original = X.copy()
    names = [f"g{i}" for i in range(24)]
    ix = pp.fit(X, [["g4", "g3"], ["g12"]], columns=names)
    X.data *= 0
    result = ix.query(["g4", "g3", "g4"])
    np.testing.assert_array_equal(result.toarray(), original[:, [4, 3, 4]].toarray())
    f = tmp_path / "plan.json"
    ix.save(f)
    loaded = pp.load(original, f, columns=names)
    np.testing.assert_array_equal(loaded.cutoffs, ix.cutoffs)
    np.testing.assert_array_equal(loaded.query(["g3"]).toarray(), original[:, [3]].toarray())
    for source, labels in [(original, names[::-1]), (X, names)]:
        with pytest.raises(ValueError, match="do not match"):
            pp.load(source, f, columns=labels)
    ob = json.loads(f.read_text())
    ob["cutoffs"] = [X.shape[0]] * X.shape[1]
    f.write_text(json.dumps(ob))
    with pytest.raises(ValueError, match="exceeds"):
        pp.load(original, f, columns=names)
    with pytest.raises(KeyError):
        ix.query(["missing"])


@pytest.mark.parametrize("seed", range(12))
def test_random_matrices(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(2, 90, size=2)
    X = sp.csr_matrix(rng.choice([0, 0, 0, 1, -3], size=(n, m)).astype(np.float32))
    X.data[::7] *= 0
    ix = pp.fit(
        X.tocoo(),
        [rng.integers(m, size=3) for _ in range(6)],
        budget=rng.uniform(0.001, 0.6),
        blocks=7,
        repeat=rng.random(),
        batch_size=seed + 1,
        weights=rng.random((2, 6)),
        max_iter=20,
    )
    X.eliminate_zeros()
    for _ in range(12):
        check(ix, X, rng.integers(m, size=rng.integers(1, 10)).tolist())


def test_score_by_enumeration():
    X = sample()
    P = [[0, 1], [0, 7], [7, 8], [9, 2]]
    w = np.array([0.25, 0.45, 0.2, 0.1])
    r = 0.35
    ix = pp.fit(X, P, weights=w, repeat=r, batch_size=3, budget=0.15)
    val = 0
    for i, j, k in itertools.product(range(4), repeat=3):
        probability = w[i] * (r * (i == j) + (1 - r) * w[j]) * (r * (j == k) + (1 - r) * w[k])
        val += probability * ix.explain(P[i] + P[j] + P[k]).saved_fraction
    assert ix.stats["scores"]["three"] == pytest.approx(val, abs=1e-10)


@pytest.mark.parametrize(
    "opts",
    [
        {"repeat": -1},
        {"budget": 1.2},
        {"batch_size": True},
        {"blocks": 0},
        {"max_iter": 0},
        {"weights": [0, 0]},
        {"weights": [1, np.nan]},
        {"weights": [1, 2, 3]},
        {"columns": ["gene"] * 24},
        {"method": "nothing"},
        {"backend": "nope"},
        {"tol": 0},
    ],
)
def test_validation(opts):
    with pytest.raises(ValueError):
        pp.fit(sample(), [[0], [1]], **opts)


def test_empty_duplicate_and_borrowed():
    X = sp.csr_matrix((7, 4))
    check(pp.fit(X, [[3]]), X, [3, 0])
    X = sp.csr_matrix(([1, 2, 0], [0, 0, 1], [0, 3, 3]), shape=(2, 3))
    with pytest.raises(ValueError):
        pp.fit(X, [[1]], copy=False)
    ix = pp.fit(X, [[0], [1]])
    assert ix.query([0, 1]).toarray().tolist() == [[3, 0], [0, 0]]
    assert X.nnz == 3
    assert pp.fit(sample(), [[2]], copy=False).query([1]).shape == (150, 1)
    for panels in [[], [[]]]:
        with pytest.raises(ValueError):
            pp.fit(sample(), panels)
    with pytest.raises(TypeError):
        pp.fit(np.eye(3), [[1]])
    with pytest.raises(TypeError):
        ix.query([True])
    with pytest.raises(IndexError):
        ix.query([-1])


def test_compare():
    X = sample()
    report = pp.compare(X, [[1, 2], [4]], [[2, 1], [7, 7], []], trials=2)
    assert [x["method"] for x in report] == ["csr", "whole", "uniform", "three"]
    assert all(x["verified"] == 6 for x in report)


def test_anndata():
    ad = pytest.importorskip("anndata")
    X = sample()
    obj = ad.AnnData(X)
    obj.var_names = [f"v{i}" for i in range(24)]
    obj.layers["custom"] = 2 * X
    ix = pp.fit(obj, [["v1", "v3"], ["v4"]], layer="custom")
    np.testing.assert_array_equal(
        ix.query(["v3", "v1"]).toarray(), (2 * X[:, [3, 1]]).toarray()
    )


def test_accelerated():
    pytest.importorskip("highspy")
    X = sample()
    ix = pp.fit(X, [[0, 1], [6, 7]], budget=0.05, backend="highspy")
    assert ix.stats["solver"] == "highspy"
    check(ix, X, [6, 7])


def test_csc():
    X = sample()
    result = pp.compare(X, [[1], [2]], [[3, 2, 1], [1, 1, 1], []], methods=["three"], full=True)
    assert result[-1]["method"] == "csc" and result[-1]["extra_bytes"] > 0
    assert result[-1]["verified"] == 9


def test_normalized_probabilities():
    from panelprefix._plan import demand

    rng = np.random.default_rng(2000)
    p = np.array([rng.permutation(np.arange(1, 129, dtype=float)) ** -1.1 for _ in range(2)])
    p /= p.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(demand(p, 128), p)
