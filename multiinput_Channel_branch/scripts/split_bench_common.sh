#!/usr/bin/env bash
# Helpers used by the separate benchmark and Euler scripts.

split_parse_args() {
    SPLIT_OUT=""
    SPLIT_QUICK=0
    while (($#)); do
        case "$1" in
            -o)
                (($# >= 2)) || { echo "error: -o needs a directory" >&2; return 1; }
                [[ -z $SPLIT_OUT ]] || { echo "error: specify -o only once" >&2; return 1; }
                SPLIT_OUT=$2
                shift 2 ;;
            --quick) SPLIT_QUICK=1; shift ;;
            -h|--help) return 2 ;;
            *) echo "error: unknown argument '$1'; use -o DIR or --quick" >&2; return 1 ;;
        esac
    done
}

split_create_output() {
    local label=$1
    if [[ -z $SPLIT_OUT ]]; then
        mkdir -p "$ROOT/results"
        SPLIT_OUT=$(mktemp -d "$ROOT/results/${label}-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    else
        mkdir -p "$(dirname -- "$SPLIT_OUT")"
        if ! mkdir -- "$SPLIT_OUT"; then
            echo "error: cannot create new results directory '$SPLIT_OUT' (it may already exist)" >&2
            echo "Choose a new directory; existing results are never reused." >&2
            return 1
        fi
    fi
    echo "Results directory: $SPLIT_OUT" >&2
}

split_record_settings() {
    local kind=$1 channel=${2:-} name
    {
        printf 'benchmark=%s\nchannel=%s\nquick=%s\n' "$kind" "${channel:-not_applicable}" "$SPLIT_QUICK"
        printf 'date=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
        printf 'job_id=%s\narray_job_id=%s\narray_task_id=%s\nrestart_count=%s\n' \
            "${SLURM_JOB_ID:-}" "${SLURM_ARRAY_JOB_ID:-}" \
            "${SLURM_ARRAY_TASK_ID:-}" "${SLURM_RESTART_COUNT:-0}"
        for name in IMPLS OMP_IMPLS CUDA_IMPLS SIZES KS OMP_SIZES OMP_KS THREADS SCHEDULES BLOCK_SIZES BLOCK_KS BLOCKS BLOCK \
                    CHANNELS CH_SIZES CH_KS CH_BLOCK_CS CH_BLOCK_SIZES CH_BLOCK_KS \
                    WARMUP ITERS CHECK TORCH REQUIRE_ALL_IMPLS PYTHON AUTO_PLOT PLOT_PYTHON PLOT_REQUIRED \
                    OMP_NUM_THREADS OMP_DYNAMIC OMP_PROC_BIND OMP_PLACES CONV; do
            if [[ -v $name ]]; then
                printf '%s=%q\n' "$name" "${!name}"
            else
                printf '%s=%s\n' "$name" '<benchmark default>'
            fi
        done
        if command -v sha256sum >/dev/null; then
            echo; echo 'Script hashes:'
            sha256sum "$ROOT/scripts/bench_split_base.sh" "$0"
        fi
    } > "$SPLIT_OUT/benchmark_config.txt"
}

split_require_csv() {
    local file
    for file in "$@"; do
        if [[ ! -s $SPLIT_OUT/$file ]]; then
            echo "error: no data was written to $SPLIT_OUT/$file" >&2
            echo "Check implementations.txt, errors.log, skipped.log and the job log." >&2
            return 1
        fi
    done
}

# Retain custom selections, but never benchmark the two explicitly excluded
# names even if a previous shell exported them in CUDA_IMPLS.
split_select_cuda_impls() {
    local requested=${CUDA_IMPLS:-"cuda cuda_opt cuda_const cuda_tiled_const cuda_multiout cuda_multiout_const cuda_multiout_tiled cuda_multiout_tiled_const"}
    local impl
    local -a selected=()
    for impl in $requested; do
        case "$impl" in
            cuda_tiled|cuda_tiled_mo) echo "excluding unavailable implementation: $impl" >&2 ;;
            cuda*) selected+=("$impl") ;;
            *) echo "error: invalid CUDA implementation '$impl'" >&2; return 1 ;;
        esac
    done
    ((${#selected[@]})) || { echo 'error: no CUDA implementations selected' >&2; return 1; }
    export IMPLS="${selected[*]}"
}

# Check before the long benchmark, while allowing measurements to continue if
# the plotting environment is missing unless strict plotting is requested.
split_plot_preflight() {
    local configured_plot_python=${PLOT_PYTHON:-}
    export AUTO_PLOT=${AUTO_PLOT:-1}
    export PLOT_REQUIRED=${PLOT_REQUIRED:-0}
    export PLOT_PYTHON=${PLOT_PYTHON:-${PYTHON:-python3}}
    SPLIT_PLOT_READY=0
    SPLIT_PLOT_REASON=''
    [[ $AUTO_PLOT == 0 || $AUTO_PLOT == 1 ]] || { echo 'error: AUTO_PLOT must be 0 or 1' >&2; return 1; }
    [[ $PLOT_REQUIRED == 0 || $PLOT_REQUIRED == 1 ]] || { echo 'error: PLOT_REQUIRED must be 0 or 1' >&2; return 1; }
    if [[ $AUTO_PLOT == 0 ]]; then
        SPLIT_PLOT_REASON='disabled by AUTO_PLOT=0'
        echo "Automatic plotting $SPLIT_PLOT_REASON." >&2
        return 0
    fi
    if [[ ! -f $ROOT/scripts/plot.py ]]; then
        SPLIT_PLOT_REASON='scripts/plot.py is missing'
    elif "$PLOT_PYTHON" -c 'import numpy, pandas, matplotlib' >/dev/null 2>&1; then
        SPLIT_PLOT_READY=1
        echo "Automatic plotting enabled with $PLOT_PYTHON." >&2
        return 0
    elif [[ -z $configured_plot_python && $PLOT_PYTHON != python3 ]] && \
         python3 -c 'import numpy, pandas, matplotlib' >/dev/null 2>&1; then
        export PLOT_PYTHON=python3
        SPLIT_PLOT_READY=1
        echo 'Automatic plotting enabled with python3.' >&2
        return 0
    else
        SPLIT_PLOT_REASON="cannot import numpy, pandas and matplotlib using $PLOT_PYTHON"
    fi
    echo "warning: automatic plots will be skipped: $SPLIT_PLOT_REASON" >&2
    echo 'Set PLOT_PYTHON to a Python environment with numpy, pandas and matplotlib.' >&2
    [[ $PLOT_REQUIRED != 1 ]]
}

split_plot_results() {
    local result_dir=$1 plot_dir="$ROOT/plots/$(basename "$1")" status reason=''
    if [[ $AUTO_PLOT == 0 ]]; then
        status=disabled
        reason=$SPLIT_PLOT_REASON
    elif [[ $SPLIT_PLOT_READY != 1 ]]; then
        status=skipped
        reason=$SPLIT_PLOT_REASON
    elif "$PLOT_PYTHON" "$ROOT/scripts/plot.py" "$result_dir" -o "$plot_dir"; then
        status=generated
        echo "Automatic plots -> $plot_dir" >&2
    else
        status=failed
        reason='scripts/plot.py returned a nonzero exit status; inspect the job log'
        echo "warning: automatic plotting failed; benchmark CSVs remain in $result_dir" >&2
    fi
    {
        printf 'status=%s\npython=%s\nplots=%s\n' "$status" "$PLOT_PYTHON" "$plot_dir"
        [[ -z $reason ]] || printf 'reason=%s\n' "$reason"
    } > "$result_dir/plot_status.txt"
    if [[ $status == skipped || $status == failed ]]; then
        printf 'Run later: %q %q %q -o %q\n' "$PLOT_PYTHON" "$ROOT/scripts/plot.py" "$result_dir" "$plot_dir" >&2
        [[ $PLOT_REQUIRED != 1 ]] || return 1
    fi
    return 0
}

# Slurm runs a copy of the batch script, so $0 does not locate the checkout.
# Start from the submit directory (or PROJECT_DIR) and walk up to the project.
split_find_project() {
    local dir
    dir=$(cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd -P) || return 1
    while [[ ! -f $dir/Makefile || ! -f $dir/scripts/bench_split_base.sh ]]; do
        [[ $dir != / ]] || {
            echo 'error: project not found; submit from the project or set PROJECT_DIR' >&2
            return 1
        }
        dir=$(dirname -- "$dir")
    done
    ROOT=$dir
    cd "$ROOT"
}

split_load_modules() {
    local modules=$1 m
    [[ -n $modules ]] || return 0
    if ! command -v module >/dev/null 2>&1; then
        echo "error: 'module' command not found; set the module list to an empty value if not needed" >&2
        return 1
    fi
    set +u  # Some Lmod versions read unset variables.
    for m in $modules; do
        if ! module load "$m"; then
            set -u
            echo "error: could not load '$m'; check module avail and set CPU_MODULES or CUDA_MODULES" >&2
            return 1
        fi
    done
    set -u
}

split_build_and_test() {
    local cuda=$1 filter=$2 tmp_root=${TMPDIR:-/tmp}
    # Limit the unit-test/probe default to the allocation. The OpenMP sweep
    # overrides OMP_NUM_THREADS for each measured configuration.
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
    [[ -d $tmp_root ]] || tmp_root=/tmp
    SPLIT_BUILD_DIR=$(mktemp -d "$tmp_root/conv-split-${SLURM_JOB_ID:-local}-XXXXXXXX")
    # Only this newly-created temporary build directory is removed on exit.
    trap 'rm -rf -- "$SPLIT_BUILD_DIR"' EXIT
    make -j "${SLURM_CPUS_PER_TASK:-1}" "CUDA=$cuda" "BIN=$SPLIT_BUILD_DIR" \
        "$SPLIT_BUILD_DIR/conv" "$SPLIT_BUILD_DIR/test_conv"
    "$SPLIT_BUILD_DIR/test_conv" --impl "$filter"
    export CONV="$SPLIT_BUILD_DIR/conv"
}
