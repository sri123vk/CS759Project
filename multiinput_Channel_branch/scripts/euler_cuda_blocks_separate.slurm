#!/usr/bin/env bash
#SBATCH --job-name=conv-cuda-blocks
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-cuda-blocks-%j.out
#SBATCH --open-mode=append

# Submit: sbatch scripts/euler_cuda_blocks_separate.slurm [--quick]
set -euo pipefail
dir=$(cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd -P)
while [[ ! -f $dir/Makefile || ! -f $dir/scripts/split_bench_common.sh ]]; do
    [[ $dir != / ]] || { echo 'error: project not found; set PROJECT_DIR' >&2; exit 1; }
    dir=$(dirname -- "$dir")
done
ROOT=$dir
source "$ROOT/scripts/split_bench_common.sh"
split_find_project

# Set CUDA_MODULES='' when nvcc is already on PATH and no module is needed.
split_load_modules "${CUDA_MODULES-nvidia/cuda}"
split_plot_preflight
command -v nvcc >/dev/null || { echo 'error: nvcc not found; check CUDA_MODULES' >&2; exit 1; }
export OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
split_build_and_test 1 cuda

out="results/cuda-single-blocks-${SLURM_JOB_ID:?submit with sbatch}-r${SLURM_RESTART_COUNT:-0}"
"$ROOT/scripts/bench_cuda_blocks_separate.sh" -o "$out" "$@"
split_plot_results "$out"
