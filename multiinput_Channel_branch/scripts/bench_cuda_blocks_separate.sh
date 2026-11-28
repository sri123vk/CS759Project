#!/usr/bin/env bash
# Single-channel CUDA block-shape sweep.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
source "$ROOT/scripts/split_bench_common.sh"

if split_parse_args "$@"; then :; else
    rc=$?; echo "Usage: $0 [-o NEW_RESULTS_DIR] [--quick]" >&2
    ((rc == 2)) && exit 0 || exit "$rc"
fi

split_select_cuda_impls
# Unlike the original default of 1024/2048, include every baseline image size.
if ((!SPLIT_QUICK)); then
    export BLOCK_SIZES=${BLOCK_SIZES:-${SIZES:-"16 32 64 128 256 512 1024 2048"}}
fi
export TORCH=0 CHECK=${CHECK:-1} OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE}

split_create_output cuda-single-blocks
split_record_settings cuda_single_blocks 1
args=(); ((SPLIT_QUICK)) && args+=(--quick)
"$ROOT/scripts/bench_split_base.sh" -o "$SPLIT_OUT" "${args[@]}" baseline cuda_blocks
split_require_csv baseline.csv cuda_blocks.csv
