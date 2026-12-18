# Reproducing the software check

The method manuscript is **Three layers suffice for robust partial indexing**, a working paper on shared scans of sparse matrices. PanelPrefix is a separate Python implementation of its fit and query path. It uses SciPy sparse outputs. The manuscript's C++ and SQL elapsed times do not describe this package.

## What was checked on 18 December 2026

- The comparison used three 10x Genomics matrices, two sampled panel libraries and three layouts per combination. A 5% posting cap, seed 2000, batches of eight and zero forced repetition matched the execution settings of the paper.
- All 18 fitted layouts matched every archived column cutoff and posting count. Each layout was tested on 24 midpoint batches. The 432 resulting sparse outputs and column ID lists matched independent slicing from a complete SciPy CSC copy. The same requests are reused across methods. The exact numbers are in validation.csv.
- Early testing detected a discrepancy in one layout when supplied probabilities were unnecessarily rescaled. Preserving already normalized vectors fixed it. Floating-point LP optima can differ across solver versions and machines. Correct output and respecting the cap are more important than reproducing a tie.
- The local checks used Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, highspy 1.16.1 and AnnData 0.13.5 on Linux. The test suite covers both solver paths and the AnnData layer interface. These tests ran in one computing environment. They do not establish independent replication, hardware performance or biological validity.

## How to run

The optional examples/paper_check.py uses the research directory in the GitHub release. Follow research/README.md to prepare the cached CSR arrays and runs/*.aug plans. The script expects the paper archive's native little-endian binary format on a trusted system. Install this project with its fast extra. From the repository root run the following command.

```bash
python examples/paper_check.py research
```

The default output is validation.csv in your working directory. Compare with docs/validation.csv. The primary matrices and catalogue downloads are unnecessary for ordinary use, the quickstart or tests. Use of third-party datasets remains subject to their terms.

## Provenance

The research draft has not been peer-reviewed. The group entry in CITATION.cff identifies the software contributors. It does not assign authorship of the related manuscript.
