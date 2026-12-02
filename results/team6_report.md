# Team 6: Distributed Sparse Matrix-Vector Multiplication

## Objective and approach

This study implements double-precision `y = A*x` using the SuiteSparse Matrix Market files in `datasets/original`. The 1D implementation assigns contiguous rows by equal-row cuts or by cumulative nonzero counts. Each rank identifies distinct off-rank vector indices, exchanges index requests once during setup, and exchanges only the requested vector values during each timed iteration using nonblocking point-to-point MPI. In-flight values overlap the local-nonzero multiply; remote nonzeros are accumulated after the receive completes. The 2D implementation uses a near-square Cartesian-like process grid, distributes matrix blocks by row and column, broadcasts each column-owned vector segment down its process-column communicator, exchanges remote vector values within process rows, and sums partial output rows within each process row.

The 1D row partition has two policies: equal contiguous row counts (`rows`) and contiguous row cuts selected from cumulative nonzero counts (`nnz`). In either policy, setup deduplicates the off-rank column indices needed by each rank and exchanges those index requests; each iteration sends only their corresponding double-precision values with `MPI_Isend`/`MPI_Irecv`. Local-entry multiplies execute while those messages are in flight, then received values are used for remote-entry multiplies. The 2D layout uses row and column process communicators: column-owned vector blocks are broadcast down process columns, halo values move among process-row peers, and partial y rows are reduced to column zero.

All runs use the vector files supplied with the dataset and validate the final output against a serial reference loop on rank 0 before reporting success. Timings are reported as the maximum rank time; communication bytes count per-iteration MPI payloads for remote-vector exchange and 2D output reduction (sent/received separately in `rank_metrics.csv`). One-time matrix/vector distribution is excluded. The compute/communication figure uses max-rank phase timings; exposed communication includes synchronization and non-overlapped work, not MPI library internal counters.

## Dataset and measured results

The analyzed run covers 13 matrices, with row-irregularity `max(nnz per row)/mean(nnz per row)` ranging from qpband (1.33) to TSOPF_FS_b39_c19 (1465.43). The largest matrix by nnz is mixtank_new (1,995,041 entries).

The recorded experiment contains 195 matrix/layout/rank configurations with 975 timed iteration samples. Every measured rank count is represented: 1, 2, 4, 8, 16.

Across the recorded configurations, the highest observed throughput is 6.4898 GFLOP/s for Goodwin_071 using row/rows on 8 rank(s). The highest speedup over the matching one-rank configuration is 2.81x (Goodwin_071, row/rows, 8 ranks). Median speedup over all measured multi-rank configurations is 1.25x. These are measurements from this run, not hardware-independent performance claims.

Summing the mean per-iteration payload sent across all matrix/layout/rank configurations gives 127,961,472 bytes. Use `communication_summary.csv` for per-rank totals and `analysis_summary.csv` for individual measured configurations. Compare 1D row-balanced and nnz-balanced layouts to see the effect of row-length skew; the 2D layout exchanges column-block vector data and reduces partial row outputs, so its extra communication must be weighed against its parallel work distribution.

### Bytes sent by rank count

The following averages pool the 13 matrices and three layout variants at each rank count. `Mean bytes sent per rank` is aggregate mean payload divided by the number of rank/configuration observations; `maximum rank send` is the largest per-rank five-iteration mean among those configurations. For exact values by rank, matrix, layout, and iteration, see `rank_metrics.csv`.

| MPI ranks | Configurations | Mean bytes sent per rank per iteration | Maximum rank send per iteration |
|---:|---:|---:|---:|
| 1 | 39 | 0 | 0 |
| 2 | 39 | 140,668 | 800,000 |
| 4 | 39 | 125,895 | 489,376 |
| 8 | 39 | 132,718 | 410,704 |
| 16 | 39 | 89,650 | 348,936 |

## Figures and interpretation

- `gflops_scaling.png`: GFLOP/s against rank count for 1D equal-row, 1D equal-nnz, and 2D layouts.
- `speedup_vs_irregularity.png`: measured speedup against row-length irregularity; equal-nnz cuts are expected to help most when long rows make equal-row partitions imbalanced, while communication and row indivisibility can limit that gain.
- `compute_communication_breakdown.png`: max-rank computation and exposed communication at the largest measured rank count.
- `communication_volume.png`: aggregate point-to-point payload sent by layout. The raw rank CSV also separates send and receive payloads per rank.

The experiment runner runs all 13 metadata-listed matrices at 1, 2, 4, 8, and 16 ranks by default; every configuration is serial-reference validated. For repeatability, record the MPI implementation/version, compiler flags, host CPU/node count, and MPI binding options alongside these generated CSVs when running on the target cluster. MPI is launched without vendor-specific affinity flags by default.

## Reproducibility

Build `src/mpi_spmv.cpp` with an MPI C++ compiler, then run `python scripts/run_experiments.py --executable PATH_TO_BINARY`. The runner creates `spmv.csv` (raw per-iteration timings) and `rank_metrics.csv` (per-rank bytes and phase timings). Run `python scripts/analyze_results.py` to generate the summary tables, plots, and this report.
