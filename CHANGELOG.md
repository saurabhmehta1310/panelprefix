# PanelPrefix releases

## 0.1.0

Initial alpha for memory-constrained column selection on in-memory sparse matrices.

- Select a uniform prefix, complete columns or up to three nested layers.
- Plan against one or two workload distributions and a nonzero posting cap.
- Query exact CSR results by feature name or ID, including union batches.
- Reopen a fingerprinted layout without fitting it again.
- Compare held-out requests with CSR and optionally a full CSC representation.

The repository includes a standalone reproducibility directory. The benchmark timings are specific to their original implementations. The software has no out-of-core support, and a posting cap does not cap total process memory.
