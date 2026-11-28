# Complete separated convolution benchmarks

This package updates the split scripts for the exact benchmark grids requested.
It needs the convolution project's existing `Makefile`, source files,
`tests/test_conv.cpp`, `scripts/sysinfo.sh`, `scripts/bench_torch.py`, and (for
plotting) `scripts/plot.py`. Extract the ZIP in the project root. Since some
filenames match the earlier split package, `unzip` asks before replacing them;
the original `scripts/bench.sh` and original Euler scripts are not replaced.

## Jobs and results

| Job | Submission script | Result CSVs |
| --- | --- | --- |
| Sequential/OpenMP | `euler_omp_separate.slurm` | `baseline.csv`, `omp.csv`, `channels.csv` |
| Single-channel CUDA | `euler_cuda_blocks_separate.slurm` | `baseline.csv`, `cuda_blocks.csv` |
| Per-channel CUDA | `euler_cuda_multi_blocks_separate.slurm` | `channels.csv`, `channel_blocks.csv` in one result directory per C |
| PyTorch CPU and GPU | `euler_torch_separate.slurm` | `torch.csv`, `torch_channels.csv` |

All scripts live in `scripts/`. There are also benchmark wrappers,
`bench_split_base.sh`, `split_bench_common.sh` and
`check_benchmark_coverage.py`; install all package files together.

The full-run defaults match the requested settings:

* Baseline sizes: 16 32 64 128 256 512 1024 2048, K = 3 5 7.
* OpenMP scaling sizes: 64 512 1024 2048, K = 3 5 7, schedules static,
  dynamic and guided. Thread counts are powers of two plus the actual CPU
  limit, bounded by the Slurm allocation.
* CUDA single-channel block sweep: every baseline size, K = 3 5 7, and all 26
  requested block shapes.
* Channel counts: 1 3 8 16 32 64. Channel sizes: 256 512 1024 2048;
  K = 3 5 7; the per-channel block sweep uses all 26 shapes.
* Baseline CUDA block: 32x8. Warmup = 2, automatic timed iterations, and
  correctness checks enabled.

The array has a separate task and directory for **each C, including C=1**.
Its C=1 `channel_blocks.csv` intentionally duplicates the overlapping C=1
points from `cuda_blocks.csv`; this preserves the requested channel-grid CSV.
Use `sbatch --array=3,8,16,32,64 ...` if that repetition is not wanted.

PyTorch is run in a dedicated job rather than repeated inside every other job.
It measures both `torch_cpu` and `torch_cudnn`, and requires a CUDA-enabled
PyTorch environment with cuDNN. The PyTorch GPU label follows the existing
`bench_torch.py` naming. The job exits with an explanation if PyTorch cannot
see a GPU or cuDNN. Set `PYTHON` to that environment's Python, for example:

```bash
export PYTHON=/absolute/path/to/torch-env/bin/python
```

The PyTorch job performs the existing floating-point reference checks; CUDA and
OpenMP jobs run their existing unit tests and compare measured non-sequential
outputs against the sequential implementation with `CHECK=1`.

## Before submitting

The CUDA jobs use these eight implementations by default:

```text
cuda cuda_opt cuda_const cuda_tiled_const cuda_multiout
cuda_multiout_const cuda_multiout_tiled cuda_multiout_tiled_const
```

The two unavailable names are excluded even if an older `CUDA_IMPLS` variable
still contains them. If any of the eight requested names is unavailable in
your build, the job stops before the sweep and reports it. To intentionally
continue with a smaller available set, set `REQUIRE_ALL_IMPLS=0`; its coverage
report will say `PARTIAL`.

The scripts request `research`, 16 CPUs, 16 GB, and three hours, as in your
attached Euler script. The CUDA and PyTorch jobs also request one GPU. Modify
or override the resource requests to fit your cluster. These full sweeps are
large: with all eight CUDA names, the requested block sweeps alone comprise
19,968 points before skips (including the repeated C=1 points), and every point
has warmups, timed iterations and a correctness check. Three hours per job may be insufficient, especially at
large C. Requeueing starts a new sweep; it does not resume partial work.
The array's `%1` concurrency limit runs at most one of its tasks at a time.

Any exported benchmark variables in your current shell override script defaults.
Unset old overrides if you want the defaults listed above. In particular,
`ITERS` and `THREADS` should be unset for the automatic settings.

## Submit

From the project root, try small jobs first:

```bash
sbatch scripts/euler_omp_separate.slurm --quick
sbatch scripts/euler_cuda_blocks_separate.slurm --quick
sbatch --array=3 scripts/euler_cuda_multi_blocks_separate.slurm --quick
sbatch scripts/euler_torch_separate.slurm --quick
squeue -u "$USER" -r
```

`--quick` reduces the sweep but not the unit tests. Any explicitly exported
sizes and other settings can override its quick defaults. When the quick jobs
are satisfactory, submit the complete sweeps:

```bash
sbatch scripts/euler_omp_separate.slurm
sbatch scripts/euler_cuda_blocks_separate.slurm
sbatch scripts/euler_cuda_multi_blocks_separate.slurm
sbatch scripts/euler_torch_separate.slurm
```

For C=16 only, use:

```bash
sbatch --array=16 scripts/euler_cuda_multi_blocks_separate.slurm
```

Results are stored in separate `results/omp-JOB-r0/`,
`results/cuda-single-blocks-JOB-r0/`, `results/cuda-C16-blocks-ARRAY-r0/`,
and `results/torch-JOB-r0/` directories. The Slurm output files are written in
the submit directory. There is no automatic merge with previous runs.

## Verify coverage

Each job saves the fully resolved settings in `coverage_plan.json`, then checks
actual rows against that plan. Inspect:

* `coverage_summary.txt` — expected, measured, unsupported, unavailable,
  missing, failed, unexpected and duplicate points for each experiment.
* `coverage_missing.csv` — the specific missing, unavailable, unsupported or
  failed points, with a reason for each.
* `unavailable_implementations.txt`, `implementations.txt`, `skipped.log`,
  `errors.log` and the Slurm output file, when present.
* `sysinfo.txt` and `benchmark_config.txt` for hardware and run settings.

`COMPLETE` means every point in that job's **selected plan** was recorded and
passed the enabled check. `PARTIAL` explicitly reports unavailable implementations
or unsupported GPU configurations; these are not treated as runtime errors.
`INCOMPLETE` identifies missing, failed, duplicate or unexpected results and
causes a nonzero job exit. `UNVERIFIED` means `CHECK=0` was selected.

After a timeout or interruption, the report can be regenerated from the saved
plan and partial CSV files:

```bash
python3 scripts/check_benchmark_coverage.py check results/your-result-directory
```

If the job timed out before it saved the plan, inspect its Slurm log instead.
A requeued job uses a new restart-count directory, starts from the beginning,
and does not overwrite the earlier result directory. Slurm logs use append mode.

## Automatic plots

After a benchmark completes successfully, each Slurm job automatically calls
`scripts/plot.py` on its own results. Figures and `summary.md` are written to
`plots/RESULT_DIRECTORY_NAME/`; the results folder also contains
`plot_status.txt`. CUDA block sweeps produce `fig6_cuda_blocks.png` when usable
block measurements are present.

The plotting Python needs `numpy`, `pandas` and `matplotlib`. The jobs use
`PLOT_PYTHON` if set; otherwise they try `PYTHON`, then `python3` if needed.
For example, before submitting, point it to your plotting environment:

```bash
export PLOT_PYTHON=/absolute/path/to/plot-env/bin/python
```

The separate `PYTHON` setting can still point to the PyTorch environment. The
job checks plotting dependencies before benchmarking. If they are missing, a
warning appears in the Slurm log; the benchmark continues, and `plot_status.txt`
records the skipped plot after the job. To require plotting dependencies and
fail early if they are missing, set `PLOT_REQUIRED=1`. A plotting failure does
not delete the CSVs; with `PLOT_REQUIRED=1` it also gives the job a nonzero
exit. Set `AUTO_PLOT=0` to disable plotting deliberately.

If a benchmark fails or times out before completing, automatic plotting does
not run. After activating an environment with the plotting dependencies, you
can plot saved data manually:

```bash
python3 scripts/plot.py results/cuda-C16-blocks-12345-r0
```

Substitute the actual array ID. Each automatic plot uses only its own job's
rows; plots combining multiple jobs require an explicitly assembled, compatible
dataset. Check hardware, compiler and settings before comparing across nodes.
