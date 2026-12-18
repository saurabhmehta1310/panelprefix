# Three layers suffice for robust partial indexing

This directory supports the PanelPrefix 0.1.0 software release. It contains the numerical results, solver snapshots, reference implementations and input checksums for the working manuscript. The article itself and all third-party input data are separate. The experiments use synthetic request probabilities over empirical panel catalogues. They do not measure biological outcomes.

Run every command below from this directory with Python 3.12 and assertions enabled. The package source and its own test suite live one level up. Use a separate Python environment for the pinned experiment dependencies.

## Quick verification without raw matrices

Use the directory containing this README as your working directory. The original run used Linux x86-64, Python 3.12.16 and g++ 14.2.0. The example in Section 4 is independently checkable with the Python standard library. Keep Python and C++ assertions enabled.

```bash
python atlas/sharp.py
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python atlas/test_depth.py
python atlas/report.py
python atlas/audit.py
```

The audit checks the archived observations against the values transcribed into expected.json from Tables 3 and 4. The report writes plots and summary CSVs. The solver snapshots are per-panel depth vectors and optimization diagnostics. The benchmark CSVs report C++ and DuckDB runs. Benchmark the Python module separately.

## Recompute from primary inputs

Keep one untouched copy of the archive. These commands overwrite output tables. The input files are linked by fetch.py and verified against sha256.txt. No patient information or row-level outputs are shipped. Enrichr libraries can be revised upstream. A checksum failure means the experiment would use different inputs.

```bash
export OPENBLAS_NUM_THREADS=1
python fetch.py
python atlas/prepare.py
mkdir -p runs
python atlas/fit.py
python atlas/physical.py
python atlas/compress.py
python atlas/order.py
python atlas/sweep.py
g++ -std=c++17 -O3 atlas/bench.cpp -o bench
python atlas/bench.py
python atlas/sqlbench.py
python atlas/report.py
```

The supplied runs directory contains all 180 fractional solutions, but no panel lists or row indices. fit.py skips completed cases. For independent refitting, move runs to a backup directory before creating a new empty runs directory. The fit uses five processes, each with a one-thread LP solver. It can take several minutes. The DuckDB benchmark uses one execution thread and a 2.6 GB database memory limit, with additional Python and output memory. Timing observations vary with machine and contention. The numerical audit is for the shipped CSVs, so a difference after timing a new machine is expected. Use the archived timing rows for the numerical audit, as new timings will vary.

## What to inspect

- sharp.py enumerates feasible vertices, brackets the crossing using rational endpoints and checks the directions of the two slopes. Only the decimal display uses a floating-point square root.
- test_depth.py compares the interval formula with explicit ordered batches, tests the sorted linear cuts and compares small optimization results against all column subsets on a grid of mixture weights.
- design.py contains the previous whole-column design and panel mapping. depth.py and fit.py implement the search described in Section 5. physical.py charges actual posting counts. compress.py uses the homogeneous net derivative to sparsify the selected chain. order.py rebuilds physical plans under reordered blocks. sweep.py tests a pass through the 128 sampled panels in original catalogue order.
- In all new CSVs i is the matrix index in the order PBMC 3k, PBMC 10k, mouse brain. j is 0 for CellMarker and 1 for PanglaoDB. Seed s means NumPy seed 2000+s. Cap and repeat are percentages. Savings and gaps in CSVs are fractions. Time measurements are milliseconds except fit_sec. The third permutation is drawn from the same generator after the two design scenarios.
- depth.csv records Whole, Uniform (flat) and Depth for 180 cases each. fit_ub and fit_lb concern homogeneous scan coverage. whole_bound applies to whole-column designs alone. compress.csv gives the homogeneous before and after scores, layer counts and physical outcomes for Three. The physical and worst columns report net savings at the worst common mixture. The third and unseen columns refer to the third ranking. orders.csv and sweep.csv are stress tests.
- bench.csv records 3,888 C++ executions. Sequence positions 0 through 23 use midpoint demand and 24 through 35 the third law. duck.csv records 864 DuckDB executions from the first 12 measured midpoint batches. In DuckDB the label colsort means full column order, and base means row order. In C++ full means full CSC and scan means CSR. Build times are repeated per observation and must not be summed. Table 4 uses wall time. The supplementary SQL CPU field measures the calling thread.
- The raw timing comparisons concern the same logical result within each engine. C++ validates every element against full CSC. SQL compares sorted, packed triples for all routes. The cross-engine check independently verifies result counts and common cutoffs. It does not directly compare individual cross-engine triples. Storage caps count copied nonzeros. They do not equalize physical memory across systems.
