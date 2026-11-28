#!/usr/bin/env bash
#SBATCH --job-name=conv-torch
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-torch-%j.out
#SBATCH --open-mode=append

# Submit: sbatch scripts/euler_torch_separate.slurm [--quick]
# If needed: export PYTHON=/absolute/path/to/your/torch/environment/bin/python
set -euo pipefail
dir=$(cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd -P)
while [[ ! -f $dir/Makefile || ! -f $dir/scripts/split_bench_common.sh ]]; do
    [[ $dir != / ]] || { echo 'error: project not found; set PROJECT_DIR' >&2; exit 1; }
    dir=$(dirname -- "$dir")
done
ROOT=$dir
source "$ROOT/scripts/split_bench_common.sh"
split_find_project

split_load_modules "${CUDA_MODULES-nvidia/cuda}"
export PYTHON=${PYTHON:-python3}
split_plot_preflight
"$PYTHON" -c 'import numpy, torch; assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"; assert torch.backends.cudnn.is_available(), "cuDNN is not available in this PyTorch build"' || {
    echo 'error: set PYTHON to an environment with numpy, CUDA-enabled PyTorch and cuDNN' >&2
    exit 1
}
command -v "${CXX:-g++}" >/dev/null || { echo 'error: C++ compiler not found' >&2; exit 1; }
export OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
split_build_and_test 0 omp

out="results/torch-${SLURM_JOB_ID:?submit with sbatch}-r${SLURM_RESTART_COUNT:-0}"
"$ROOT/scripts/bench_torch_separate.sh" -o "$out" "$@"
split_plot_results "$out"
