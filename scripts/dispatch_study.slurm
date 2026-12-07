#!/usr/bin/env bash
#SBATCH -J conv-dispatch
#SBATCH -p instruction
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --mem=24G
#SBATCH -t 0-00:40:00   # instruction partition allows at most 45 min
#SBATCH -o results/slurm-dispatch-%j.out
#
# Measures the dispatcher (--impl auto) directly, on one node:
#
#   channels.csv  every implementation (all four OpenMP versions, including
#                 omp_tiled, and all eight CUDA kernels at 32x8) on every
#                 workload, so the fastest one is known
#   auto.csv      --impl auto on the same workloads; the CSV row is the
#                 implementation it picked, timed like any other
#
# Compare auto.csv with the fastest row in channels.csv to get how much slower
# auto is than the best choice, and refit the model with omp_tiled included:
#   python3 scripts/fit_dispatch.py results/dispatch-<job> --report ...
#
# OpenMP runs at 16 threads with the static schedule, the setting the model
# was fitted at. seq is measured up to 512x512 only: it is never fastest
# beyond that and takes minutes at 2048x2048 with 64 channels.
#
# SIZES, KS and CS pick the workloads (defaults below). For a held-out check of
# a fitted model, use workloads it was not fitted on, e.g.
#   SIZES="384 768 1536" CS="2 4 32" sbatch scripts/dispatch_study.slurm
#
# Submit from the repository root: sbatch scripts/dispatch_study.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f Makefile && -f src/dispatch.cpp ]] || { echo "run from the repository root" >&2; exit 1; }

for m in ${CUDA_MODULES-nvidia/cuda}; do module load "$m"; done
command -v nvcc >/dev/null || { echo "nvcc not found; set CUDA_MODULES" >&2; exit 1; }

OUT=results/dispatch-${SLURM_JOB_ID:-local}
BIN=bin/disp
mkdir -p "$OUT"
LOG=$OUT/run.log
scripts/sysinfo.sh > "$OUT/sysinfo.txt" 2>&1 || true

export OMP_NUM_THREADS=16 OMP_SCHEDULE=static OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE

echo "== build" | tee -a "$LOG"
make -j 16 CUDA=1 BIN=$BIN $BIN/conv $BIN/test_conv 2>&1 | tee -a "$LOG"
echo "== tests: dispatcher" | tee -a "$LOG"
$BIN/test_conv --impl auto 2>&1 | tail -3 | tee -a "$LOG"

IMPLS="omp omp_simd omp_blocked omp_tiled cuda cuda_opt cuda_const cuda_tiled_const
       cuda_multiout cuda_multiout_const cuda_multiout_tiled cuda_multiout_tiled_const"

iters_for() {  # size C
    if (( $1 <= 512 )); then echo 20
    elif (( $1 <= 1024 )); then echo 10
    elif (( $2 >= 16 )); then echo 3
    else echo 5; fi
}

header="threads,schedule,$($BIN/conv --impl seq --size 8 --iters 1 --warmup 0 --header | head -1)"
echo "$header" > "$OUT/channels.csv"
echo "$header" > "$OUT/auto.csv"

measure() {  # impl n K C file
    local row
    if row=$($BIN/conv --impl "$1" --size "$2" --K "$3" --C "$4" \
                 --iters "$(iters_for "$2" "$4")" --warmup 2 2>>"$LOG"); then
        echo "16,static,$row" >> "$5"
    else
        echo "FAILED: $1 $2 K=$3 C=$4 (exit $?)" | tee -a "$LOG"
    fi
}

echo "== sweep" | tee -a "$LOG"
for n in ${SIZES:-256 512 1024 2048}; do
    for K in ${KS:-3 5 7}; do
        for C in ${CS:-1 3 8 16 64}; do
            (( n <= 512 )) && measure seq "$n" "$K" "$C" "$OUT/channels.csv"
            for impl in $IMPLS; do
                (( C * K * K > 4096 )) && [[ $impl == *const* ]] && continue
                measure "$impl" "$n" "$K" "$C" "$OUT/channels.csv"
            done
            measure auto "$n" "$K" "$C" "$OUT/auto.csv"
            echo "  ${n}^2 K=$K C=$C done" | tee -a "$LOG"
        done
    done
done
echo "done: $OUT ($(($(wc -l < "$OUT/channels.csv") - 1)) rows, $(($(wc -l < "$OUT/auto.csv") - 1)) auto rows)" | tee -a "$LOG"
