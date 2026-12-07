# Dispatcher cost model

Data: `results/euler-127842+omp-128679`, `results/dispatch-145491`. OpenMP at 16 threads, static; CUDA end-to-end at 32x8.

## Fit per implementation

| impl | rows | median error | max error | c0 (ms) | per input elem (ns) | per output elem (ns) | per MAC (ps) |
|---|---|---|---|---|---|---|---|
| omp | 81 | 6% | 23% | 0.0057 | 0.750 | 0.013 | 57.657 |
| omp_blocked | 81 | 20% | 68% | 0.0086 | 0.059 | 0.000 | 9.328 |
| omp_simd | 81 | 7% | 41% | 0.0064 | 0.004 | 0.000 | 8.090 |
| omp_tiled | 60 | 12% | 64% | 0.0135 | 0.050 | 0.000 | 4.570 |
| seq | 69 | 12% | 33% | 0.0000 | 3.104 | 0.000 | 563.706 |
| cuda | 81 | 7% | 30% | 0.0382 | 0.177 | 0.218 | 1.346 |
| cuda_const | 81 | 6% | 31% | 0.0384 | 0.173 | 0.224 | 1.108 |
| cuda_multiout | 81 | 10% | 27% | 0.0416 | 0.171 | 0.202 | 1.388 |
| cuda_multiout_const | 81 | 10% | 29% | 0.0419 | 0.174 | 0.201 | 1.199 |
| cuda_multiout_tiled | 81 | 9% | 28% | 0.0416 | 0.177 | 0.200 | 1.305 |
| cuda_multiout_tiled_const | 81 | 9% | 26% | 0.0415 | 0.177 | 0.201 | 0.968 |
| cuda_opt | 81 | 8% | 23% | 0.0410 | 0.177 | 0.211 | 1.520 |
| cuda_tiled_const | 81 | 8% | 21% | 0.0410 | 0.180 | 0.208 | 1.002 |

## Picks

81 workloads. The model picks the fastest implementation in 78% of them and one within 10% of the fastest in 88%. Worst case: 2.24x the fastest time; geometric mean 1.031x.

| H | W | K | C | picked | fastest | picked / fastest |
|---|---|---|---|---|---|---|
| 16 | 16 | 3 | 1 | seq | seq | 1.00 |
| 32 | 32 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 64 | 64 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 128 | 128 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 2048 | 2048 | 3 | 1 | omp_simd | omp_simd | 1.00 |
| 16 | 16 | 5 | 1 | seq | seq | 1.00 |
| 32 | 32 | 5 | 1 | omp_simd | omp_simd | 1.00 |
| 64 | 64 | 5 | 1 | omp_simd | omp_simd | 1.00 |
| 128 | 128 | 5 | 1 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 5 | 1 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 5 | 1 | omp_tiled | omp_simd | 1.01 |
| 1024 | 1024 | 5 | 1 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 5 | 1 | omp_tiled | omp_tiled | 1.00 |
| 16 | 16 | 7 | 1 | omp_simd | omp | 1.02 |
| 32 | 32 | 7 | 1 | omp_simd | omp_simd | 1.00 |
| 64 | 64 | 7 | 1 | omp_simd | omp_simd | 1.00 |
| 128 | 128 | 7 | 1 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 7 | 1 | omp_tiled | omp_simd | 1.11 |
| 512 | 512 | 7 | 1 | omp_tiled | omp_tiled | 1.00 |
| 1024 | 1024 | 7 | 1 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 7 | 1 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 3 | 3 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 3 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 3 | omp_simd | omp_simd | 1.00 |
| 2048 | 2048 | 3 | 3 | omp_simd | omp_tiled | 1.30 |
| 256 | 256 | 5 | 3 | omp_tiled | omp_simd | 1.14 |
| 512 | 512 | 5 | 3 | omp_tiled | omp_tiled | 1.00 |
| 1024 | 1024 | 5 | 3 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 5 | 3 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 7 | 3 | omp_tiled | omp_tiled | 1.00 |
| 512 | 512 | 7 | 3 | omp_tiled | omp_tiled | 1.00 |
| 1024 | 1024 | 7 | 3 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 7 | 3 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 3 | 8 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 8 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 8 | omp_simd | omp_simd | 1.00 |
| 2048 | 2048 | 3 | 8 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 5 | 8 | omp_tiled | omp_simd | 1.11 |
| 512 | 512 | 5 | 8 | omp_tiled | omp_tiled | 1.00 |
| 1024 | 1024 | 5 | 8 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 5 | 8 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 7 | 8 | omp_tiled | omp_tiled | 1.00 |
| 512 | 512 | 7 | 8 | cuda_multiout_tiled_const | cuda_const | 1.02 |
| 1024 | 1024 | 7 | 8 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 2048 | 2048 | 7 | 8 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 256 | 256 | 3 | 16 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 16 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 16 | omp_simd | omp_simd | 1.00 |
| 2048 | 2048 | 3 | 16 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 5 | 16 | omp_tiled | omp_simd | 1.14 |
| 512 | 512 | 5 | 16 | omp_tiled | omp_tiled | 1.00 |
| 1024 | 1024 | 5 | 16 | omp_tiled | omp_tiled | 1.00 |
| 2048 | 2048 | 5 | 16 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 7 | 16 | cuda_multiout_tiled_const | cuda_const | 1.13 |
| 512 | 512 | 7 | 16 | cuda_multiout_tiled_const | cuda_const | 1.06 |
| 1024 | 1024 | 7 | 16 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 2048 | 2048 | 7 | 16 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 256 | 256 | 3 | 32 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 32 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 32 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 5 | 32 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 5 | 32 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 5 | 32 | omp_simd | cuda_multiout_tiled_const | 1.04 |
| 256 | 256 | 7 | 32 | cuda_multiout_tiled_const | cuda_const | 1.16 |
| 512 | 512 | 7 | 32 | cuda_multiout_tiled_const | cuda_const | 1.03 |
| 1024 | 1024 | 7 | 32 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 256 | 256 | 3 | 64 | omp_simd | omp_simd | 1.00 |
| 512 | 512 | 3 | 64 | omp_simd | omp_simd | 1.00 |
| 1024 | 1024 | 3 | 64 | omp_simd | omp_simd | 1.00 |
| 2048 | 2048 | 3 | 64 | omp_simd | omp_simd | 1.00 |
| 256 | 256 | 5 | 64 | omp_tiled | omp_simd | 1.30 |
| 512 | 512 | 5 | 64 | omp_tiled | cuda_const | 2.24 |
| 1024 | 1024 | 5 | 64 | omp_tiled | cuda_multiout_tiled_const | 1.03 |
| 2048 | 2048 | 5 | 64 | omp_tiled | omp_tiled | 1.00 |
| 256 | 256 | 7 | 64 | cuda_multiout_tiled_const | cuda_const | 1.16 |
| 512 | 512 | 7 | 64 | cuda_multiout_tiled_const | cuda_const | 1.04 |
| 1024 | 1024 | 7 | 64 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
| 2048 | 2048 | 7 | 64 | cuda_multiout_tiled_const | cuda_multiout_tiled_const | 1.00 |
