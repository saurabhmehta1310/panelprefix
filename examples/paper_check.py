"""Run after preparing the separate paper archive. Usage in docs/validation.md."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from panelprefix import fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=Path("validation.csv"))
    args = p.parse_args()
    root = args.archive
    names = ["pbmc3k", "pbmc_10k_v3", "neuron_10k_v3"]
    rng = np.random.default_rng(2000)
    P = np.array([rng.permutation(np.arange(1, 129, dtype=float)) ** -1.1 for _ in range(2)])
    P /= P.sum(axis=1, keepdims=True)
    trace = np.random.default_rng(27519).choice(128, (25, 8), p=P.mean(0))[1:]
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "matrix",
                "library",
                "method",
                "paper_nnz",
                "module_nnz",
                "cutoff_matches",
                "columns",
                "max_delta",
                "matched_batches",
            ]
        )
        for i, name in enumerate(names):
            d = np.memmap(root / "cache" / (name + ".bin"), dtype=np.int32, mode="r")
            n, m, z = map(int, d[:3])
            ptr = d[3 : 4 + n]
            ids = d[4 + n : 4 + n + z]
            X = csr_matrix((d[4 + n + z :], ids, ptr), shape=(n, m), copy=False)
            reference = X.tocsc()
            for j, lib in enumerate(["CellMarker", "PanglaoDB"]):
                lines = (root / "runs" / f"{i}-{j}.aug").read_text().splitlines()
                panels = [list(map(int, line.split())) for line in lines[4:]]
                for method, key in [("whole", 0), ("uniform", 1), ("three", 3)]:
                    stops = np.fromstring(lines[key], dtype=np.int64, sep=" ")
                    ix = fit(
                        X,
                        panels,
                        weights=P,
                        budget=0.05,
                        backend="highspy",
                        method=method,
                        copy=False,
                    )
                    used = sum(
                        np.count_nonzero(
                            stops[ids[ptr[a] : ptr[b]]]
                            > np.repeat(np.arange(a, b), np.diff(ptr[a : b + 1]))
                        )
                        for a, b in [(a, min(n, a + 512)) for a in range(0, n, 512)]
                    )
                    for q in trace:
                        cols, out = ix.query_batch([panels[k] for k in q])
                        wanted = np.unique(np.concatenate([panels[k] for k in q]))
                        if (
                            not np.array_equal(cols, wanted)
                            or (out != reference[:, wanted]).nnz
                        ):
                            raise RuntimeError("Different result from direct slice")
                    row = [
                        name,
                        lib,
                        method,
                        used,
                        ix.stats["index_nnz"],
                        sum(stops == ix.cutoffs),
                        m,
                        max(abs(stops - ix.cutoffs)),
                        len(trace),
                    ]
                    print(row, flush=True)
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    main()
