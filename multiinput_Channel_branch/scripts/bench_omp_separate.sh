#!/usr/bin/env bash
# CPU baseline, OpenMP scaling and CPU multi-channel benchmarks.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
source "$ROOT/scripts/split_bench_common.sh"

if split_parse_args "$@"; then :; else
    rc=$?; echo "Usage: $0 [-o NEW_RESULTS_DIR] [--quick]" >&2
    ((rc == 2)) && exit 0 || exit "$rc"
fi

export IMPLS=${OMP_IMPLS:-"seq omp omp_simd omp_blocked"}
for impl in $IMPLS; do
    [[ $impl == seq || $impl == omp* ]] || { echo "error: invalid CPU implementation '$impl'" >&2; exit 1; }
done
export TORCH=0
export CHECK=${CHECK:-1} OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

split_create_output omp
split_record_settings omp
args=(); ((SPLIT_QUICK)) && args+=(--quick)
"$ROOT/scripts/bench_split_base.sh" -o "$SPLIT_OUT" "${args[@]}" baseline omp channels
split_require_csv baseline.csv omp.csv channels.csv
