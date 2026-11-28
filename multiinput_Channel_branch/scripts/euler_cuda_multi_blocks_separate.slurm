#!/usr/bin/env bash
#SBATCH --job-name=conv-cuda-channels
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=1,3,8,16,32,64%1
#SBATCH --output=slurm-cuda-channels-%A_%a.out
#SBATCH --open-mode=append

# Each array task is one channel count: 1, 3, 8, 16, 32 or 64.
# Submit all: sbatch scripts/euler_cuda_multi_blocks_separate.slurm [--quick]
# Submit C=16 only: sbatch --array=16 scripts/euler_cuda_multi_blocks_separate.slurm
set -euo pipefail
dir=$(cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd -P)
while [[ ! -f $dir/Makefile || ! -f $dir/scripts/split_bench_common.sh ]]; do
    [[ $dir != / ]] || { echo 'error: project not found; set PROJECT_DIR' >&2; exit 1; }
    dir=$(dirname -- "$dir")
done
ROOT=$dir
source "$ROOT/scripts/split_bench_common.sh"
split_find_project

channel=${SLURM_ARRAY_TASK_ID:?submit this script as a Slurm array}
if [[ ! $channel =~ ^[1-9][0-9]*$ ]]; then
    echo "error: array task ID must be a positive channel count, got '$channel'" >&2
    exit 1
fi
split_load_modules "${CUDA_MODULES-nvidia/cuda}"
split_plot_preflight
command -v nvcc >/dev/null || { echo 'error: nvcc not found; check CUDA_MODULES' >&2; exit 1; }
export OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
split_build_and_test 1 cuda

array_id=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:?submit with sbatch}}
out="results/cuda-C${channel}-blocks-${array_id}-r${SLURM_RESTART_COUNT:-0}"
"$ROOT/scripts/bench_cuda_multi_blocks_separate.sh" "$channel" -o "$out" "$@"
split_plot_results "$out"
