#!/usr/bin/env bash
#SBATCH --job-name=conv-omp
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-omp-%j.out
#SBATCH --open-mode=append

# Submit from the project or its scripts directory:
#   sbatch scripts/euler_omp_separate.slurm [--quick]
set -euo pipefail
dir=$(cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd -P)
while [[ ! -f $dir/Makefile || ! -f $dir/scripts/split_bench_common.sh ]]; do
    [[ $dir != / ]] || { echo 'error: project not found; set PROJECT_DIR' >&2; exit 1; }
    dir=$(dirname -- "$dir")
done
ROOT=$dir
source "$ROOT/scripts/split_bench_common.sh"
split_find_project

# The system compiler is used unless the user explicitly provides CPU_MODULES.
split_load_modules "${CPU_MODULES:-}"
split_plot_preflight
command -v "${CXX:-g++}" >/dev/null || { echo 'error: C++ compiler not found' >&2; exit 1; }
export OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE} OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
split_build_and_test 0 omp

out="results/omp-${SLURM_JOB_ID:?submit with sbatch}-r${SLURM_RESTART_COUNT:-0}"
"$ROOT/scripts/bench_omp_separate.sh" -o "$out" "$@"
split_plot_results "$out"
