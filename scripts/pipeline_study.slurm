#!/usr/bin/env bash
#SBATCH -J conv-pipeline
#SBATCH -p instruction
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --mem=24G
#SBATCH -t 0-00:40:00   # instruction partition allows at most 45 min
#SBATCH -o results/slurm-pipeline-%j.out
#
# Pinned host memory and stream pipelining vs the plain cuda path.
#
#   cuda            pageable host buffers, synchronous copies (as in every earlier run)
#   cuda_pinned     the same code on page-locked buffers
#   cuda_pipelined  page-locked buffers, output in row strips over three streams
#
# All three use the same direct kernel, so the differences are data movement
# only. Every row is checked against seq (--check, outside the timed region).
#
# 1. builds into bin/pipe (does not touch bin/), runs the tests for the new
#    paths and for cuda/32x8; stops if any fails
# 2. main sweep: sizes x K x C for the three implementations
# 3. strips sweep for cuda_pipelined
# 4. the full test suite, if there is time left
#
# Output: results/pipeline-<job>/{pipeline.csv,strips.csv,sysinfo.txt,run.log}
# Submit from the repository root: sbatch scripts/pipeline_study.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f Makefile && -f src/cuda/conv2d_cuda_pipelined.cu ]] || { echo "run from the repository root" >&2; exit 1; }

for m in ${CUDA_MODULES-nvidia/cuda}; do module load "$m"; done
command -v nvcc >/dev/null || { echo "nvcc not found; set CUDA_MODULES" >&2; exit 1; }

OUT=results/pipeline-${SLURM_JOB_ID:-local}
BIN=bin/pipe
mkdir -p "$OUT"
LOG=$OUT/run.log
scripts/sysinfo.sh > "$OUT/sysinfo.txt" 2>&1 || true
nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv >> "$OUT/sysinfo.txt" 2>&1 || true

echo "== build" | tee -a "$LOG"
make -j "${SLURM_CPUS_PER_TASK:-4}" CUDA=1 BIN=$BIN $BIN/conv $BIN/test_conv 2>&1 | tee -a "$LOG"

echo "== tests: new paths + cuda/32x8" | tee -a "$LOG"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
$BIN/test_conv --impl cuda_pi 2>&1 | tail -5 | tee -a "$LOG"
$BIN/test_conv --impl cuda/32x8 2>&1 | tail -3 | tee -a "$LOG"

iters_for() { (( $1 <= 512 )) && echo 50 || { (( $1 <= 2048 )) && echo 20 || echo 10; }; }

run() {  # strips impl size K C
    local strips=$1 impl=$2 n=$3 K=$4 C=$5 row
    local env=()   # "default": leave CONV_PIPE_STRIPS unset, so bin/conv picks
    [[ $strips == default ]] || env=(CONV_PIPE_STRIPS="$strips")
    if row=$(env ${env[@]+"${env[@]}"} $BIN/conv --impl "$impl" --size "$n" --K "$K" --C "$C" \
                 --iters "$(iters_for "$n")" --warmup 2 --check 2>>"$LOG"); then
        echo "$strips,$row"
    else
        echo "FAILED: $impl $n K=$K C=$C strips=$strips (exit $?)" | tee -a "$LOG" >&2
    fi
}
header="strips,$($BIN/conv --impl seq --size 8 --iters 1 --warmup 0 --header | head -1)"

echo "== main sweep" | tee -a "$LOG"
echo "$header" > "$OUT/pipeline.csv"
for n in 512 1024 2048 4096; do
    for K in 3 7; do
        for C in 1 8 64; do
            (( n == 4096 && C == 64 )) && continue   # 4 GB of input; skip
            for impl in cuda cuda_pinned cuda_pipelined; do
                run default "$impl" "$n" "$K" "$C" | tee -a "$OUT/pipeline.csv"
            done
        done
    done
done

echo "== strips sweep" | tee -a "$LOG"
echo "$header" > "$OUT/strips.csv"
for n in 2048 4096; do
    for C in 1 8; do
        for s in 1 2 4 8 16 32 64; do
            run "$s" cuda_pipelined "$n" 7 "$C" | tee -a "$OUT/strips.csv"
        done
    done
done

echo "== full test suite" | tee -a "$LOG"
$BIN/test_conv 2>&1 | tail -5 | tee -a "$LOG"
echo "done: $OUT" | tee -a "$LOG"
