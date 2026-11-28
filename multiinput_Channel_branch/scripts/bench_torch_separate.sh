#!/usr/bin/env bash
# PyTorch CPU and CUDA/cuDNN references, including multi-channel inputs.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
source "$ROOT/scripts/split_bench_common.sh"

if split_parse_args "$@"; then :; else
    rc=$?; echo "Usage: $0 [-o NEW_RESULTS_DIR] [--quick]" >&2
    ((rc == 2)) && exit 0 || exit "$rc"
fi

export PYTHON=${PYTHON:-python3}
export TORCH=${TORCH:-1} CHECK=${CHECK:-1}
if [[ $TORCH != 1 ]]; then
    echo 'error: this job is for PyTorch benchmarks; set TORCH=1' >&2
    exit 1
fi
# Fail clearly rather than silently producing only CPU timings.
"$PYTHON" -c 'import numpy, torch; assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"; assert torch.backends.cudnn.is_available(), "cuDNN is not available in this PyTorch build"' || {
    echo 'error: use a Python environment with numpy, CUDA-enabled PyTorch and cuDNN; set PYTHON=/path/to/python' >&2
    exit 1
}
export IMPLS=seq OMP_DYNAMIC=${OMP_DYNAMIC:-FALSE}

split_create_output torch
split_record_settings torch
args=(); ((SPLIT_QUICK)) && args+=(--quick)
"$ROOT/scripts/bench_split_base.sh" -o "$SPLIT_OUT" "${args[@]}" torch torch_channels
split_require_csv torch.csv torch_channels.csv
