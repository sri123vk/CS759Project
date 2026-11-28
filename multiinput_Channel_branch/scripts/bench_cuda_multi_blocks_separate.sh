#!/usr/bin/env bash
# Run a block-shape sweep for exactly one multi-channel input count.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
source "$ROOT/scripts/split_bench_common.sh"

usage() { echo "Usage: $0 CHANNELS [-o NEW_RESULTS_DIR] [--quick]  (CHANNELS must be positive)" >&2; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
channel=${1:-}
if [[ ! $channel =~ ^[1-9][0-9]*$ ]]; then usage; exit 1; fi
shift
if split_parse_args "$@"; then :; else
    rc=$?; usage
    ((rc == 2)) && exit 0 || exit "$rc"
fi

split_select_cuda_impls
export CH_BLOCK_CS=$channel
export CHANNELS=$channel
# Cover the same images as the existing multi-channel comparison, by default.
if ((!SPLIT_QUICK)); then
    export CH_BLOCK_SIZES=${CH_BLOCK_SIZES:-${CH_SIZES:-"256 512 1024 2048"}}
fi
export TORCH=0 CHECK=${CHECK:-1} OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE}

split_create_output "cuda-C${channel}-blocks"
split_record_settings cuda_multichannel_blocks "$channel"
args=(); ((SPLIT_QUICK)) && args+=(--quick)
"$ROOT/scripts/bench_split_base.sh" -o "$SPLIT_OUT" "${args[@]}" channels channel_blocks
split_require_csv channels.csv channel_blocks.csv
