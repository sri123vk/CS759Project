#!/usr/bin/env bash

# Full benchmark: build, test, run experiments, and plot.
#
# Run everything:
#   sbatch scripts/euler.slurm
#
# Run selected experiments:
#   sbatch scripts/euler.slurm cuda_blocks
#   sbatch scripts/euler.slurm baseline omp

#SBATCH -J conv-bench
#SBATCH -p research
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 0-03:00:00
#SBATCH -o results/slurm-%j.out

set -euo pipefail

# Submit this job from the project root.
cd "$SLURM_SUBMIT_DIR"

# Load CUDA. Use the compiler already available on PATH.
# Override MODULES only if you need specific available modules.
MODULES=${MODULES:-"nvidia/cuda"}

set +u
for m in $MODULES; do
    module load "$m" || \
        echo "warning: could not load module '$m'; check module avail" >&2
done
set -u

# CUDA is required for this full benchmark.
if ! command -v nvcc >/dev/null; then
    echo "error: nvcc not found after loading: $MODULES" >&2
    echo "Check available CUDA modules with: module avail cuda" >&2
    exit 1
fi

# Build and test on the compute node.
make clean
make -j "$SLURM_CPUS_PER_TASK" CUDA=1
make test CUDA=1

# Use a unique directory for this job's results.
OUT="results/euler-$SLURM_JOB_ID"

# If no experiments were specified, run all of them.
scripts/bench.sh -o "$OUT" "${@:-all}" || \
    echo "bench.sh reported failures; see $OUT/errors.log" >&2

# Use PLOT_PYTHON if supplied; otherwise use python3.
PLOT_PYTHON=${PLOT_PYTHON:-python3}

if "$PLOT_PYTHON" -c 'import matplotlib, numpy, pandas' >/dev/null 2>&1; then
    "$PLOT_PYTHON" scripts/plot.py "$OUT" || \
        echo "plotting failed; run scripts/plot.py $OUT in your plotting environment" >&2
else
    echo "plotting skipped: $PLOT_PYTHON needs matplotlib, numpy, and pandas" >&2
    printf 'Activate your plotting environment and run: python3 scripts/plot.py %q\n' "$OUT" >&2
fi
