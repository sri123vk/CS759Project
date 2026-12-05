#!/usr/bin/env python3
"""Record a sweep plan and audit actual CSV rows against every planned point.

Usage: check_benchmark_coverage.py check RESULTS_DIRECTORY
The benchmark invokes the internal 'plan' command before starting its sweep.
Only the Python standard library is required.
"""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import sys
from collections import Counter

SETTINGS = (
    "IMPLS", "SIZES", "KS", "OMP_SIZES", "OMP_KS", "THREADS", "SCHEDULES",
    "BLOCK_SIZES", "BLOCK_KS", "BLOCKS", "BLOCK", "CHANNELS", "CH_SIZES",
    "CH_KS", "CH_BLOCK_CS", "CH_BLOCK_SIZES", "CH_BLOCK_KS", "NPROC",
    "WARMUP", "ITERS", "CHECK", "TORCH", "REQUIRE_ALL_IMPLS",
)
FIELDS = ("impl", "H", "W", "K", "C", "bx", "by", "threads", "schedule")


def words(plan, name):
    return plan["settings"][name].split()


def block(plan):
    value = words(plan, "BLOCK")
    if value == ["auto"]:
        return ("*", "*")
    if len(value) != 2:
        raise ValueError("BLOCK must contain two dimensions or 'auto'")
    return tuple(value)


def key(impl, size, kernel, channels="1", bx="", by="", threads="", schedule=""):
    return tuple(map(str, (impl, size, size, kernel, channels, bx, by, threads, schedule)))


def plan_expected(plan):
    s = plan["settings"]
    impls = words(plan, "IMPLS")
    cpu = lambda impl: (s["NPROC"], "static") if impl.startswith("omp") else ("1", "")
    cuda_block = block(plan)
    requested = set(plan["experiments"])
    if "channels" in requested and s["TORCH"] != "0":
        requested.add("torch_channels")
    expected = {}

    if "baseline" in requested:
        points = set()
        for impl, n, k in itertools.product(impls, words(plan, "SIZES"), words(plan, "KS")):
            if impl.startswith("cuda"):
                points.add(key(impl, n, k, bx=cuda_block[0], by=cuda_block[1]))
            else:
                t, schedule = cpu(impl)
                points.add(key(impl, n, k, threads=t, schedule=schedule))
        expected["baseline"] = points

    if "omp" in requested:
        points = set()
        for n, k in itertools.product(words(plan, "OMP_SIZES"), words(plan, "OMP_KS")):
            if "seq" in impls:
                points.add(key("seq", n, k, threads="1"))
            for impl, schedule, t in itertools.product(
                (i for i in impls if i.startswith("omp")), words(plan, "SCHEDULES"), words(plan, "THREADS")
            ):
                points.add(key(impl, n, k, threads=t, schedule=schedule))
        expected["omp"] = points

    def shapes():
        for item in words(plan, "BLOCKS"):
            x, y = item.split("x")
            if int(x) * int(y) <= 1024:
                yield x, y

    if "cuda_blocks" in requested:
        expected["cuda_blocks"] = {
            key(impl, n, k, bx=x, by=y)
            for impl, n, k, (x, y) in itertools.product(
                (i for i in impls if i.startswith("cuda")), words(plan, "BLOCK_SIZES"),
                words(plan, "BLOCK_KS"), tuple(shapes()))
        }

    if "channels" in requested:
        points = set()
        for impl, n, k, c in itertools.product(
            impls, words(plan, "CH_SIZES"), words(plan, "CH_KS"), words(plan, "CHANNELS")
        ):
            if impl.startswith("cuda"):
                points.add(key(impl, n, k, c, bx=cuda_block[0], by=cuda_block[1]))
            else:
                t, schedule = cpu(impl)
                points.add(key(impl, n, k, c, threads=t, schedule=schedule))
        expected["channels"] = points

    if "channel_blocks" in requested:
        expected["channel_blocks"] = {
            key(impl, n, k, c, x, y)
            for impl, c, n, k, (x, y) in itertools.product(
                (i for i in impls if i.startswith("cuda")), words(plan, "CH_BLOCK_CS"),
                words(plan, "CH_BLOCK_SIZES"), words(plan, "CH_BLOCK_KS"), tuple(shapes()))
        }

    for experiment, sizes, kernels, channels in (
        ("torch", "SIZES", "KS", ["1"]),
        ("torch_channels", "CH_SIZES", "CH_KS", words(plan, "CHANNELS")),
    ):
        if experiment in requested and s["TORCH"] != "0":
            points = set()
            for impl, n, k, c in itertools.product(
                ("torch_cpu", "torch_cudnn"), words(plan, sizes), words(plan, kernels), channels
            ):
                points.add(key(impl, n, k, c, threads=s["NPROC"] if impl == "torch_cpu" else ""))
            expected[experiment] = points
    return expected


def row_key(row, exp, plan):
    data = tuple((row.get(field) or "").strip() for field in FIELDS)
    if exp in ("baseline", "channels") and block(plan) == ("*", "*") and data[0].startswith("cuda"):
        data = data[:5] + ("*", "*") + data[7:]
    return data


def parse_skips(directory, plan):
    skipped = {}
    path = directory / "skipped_points.tsv"
    if not path.exists():
        return skipped
    for line in path.read_text(encoding="utf-8").splitlines():
        experiment, threads, schedule, command = line.split("\t", 3)
        args = shlex.split(command)
        def option(flag, default=""):
            return args[args.index(flag) + 1] if flag in args else default
        impl, n, k, c = option("--impl"), option("--size"), option("--K"), option("--C", "1")
        bx = by = ""
        if "--block" in args:
            pos = args.index("--block")
            if args[pos + 1] == "auto":
                bx = by = "*"
            else:
                bx, by = args[pos + 1:pos + 3]
        if experiment in ("baseline", "channels") and block(plan) == ("*", "*") and impl.startswith("cuda"):
            bx = by = "*"
        skipped.setdefault(experiment, set()).add(key(impl, n, k, c, bx, by, threads, schedule))
    return skipped


def save_plan(directory, experiments):
    unknown = [e for e in experiments if e not in
               {"baseline", "omp", "cuda_blocks", "channels", "channel_blocks", "torch", "torch_channels"}]
    if unknown:
        raise ValueError("unknown experiment(s): " + ", ".join(unknown))
    settings = {name: os.environ.get(name, "") for name in SETTINGS}
    plan = {"schema": 1, "experiments": experiments, "settings": settings}
    plan_expected(plan)  # Validate the plan before storing it.
    (directory / "coverage_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def check(directory):
    plan = json.loads((directory / "coverage_plan.json").read_text(encoding="utf-8"))
    expected = plan_expected(plan)
    unavailable_file = directory / "unavailable_implementations.txt"
    unavailable = set(unavailable_file.read_text().split()) if unavailable_file.exists() else set()
    skipped = parse_skips(directory, plan)
    checking = plan["settings"]["CHECK"] != "0"
    issues = []
    summaries = []
    unexpected_count = 0
    failed_count = 0
    missing_count = 0
    partial_count = 0
    unverified_count = 0

    for exp, wanted in expected.items():
        path = directory / f"{exp}.csv"
        found = {}
        duplicates = Counter()
        unexpected = 0
        if path.exists():
            with path.open(newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                required = {"impl", "H", "W", "K", "C", "bx", "by", "threads", "schedule", "median_ms", "pass"}
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(f"{path}: missing CSV columns {sorted(required - set(reader.fieldnames or []))}")
                for row in reader:
                    item = row_key(row, exp, plan)
                    if item not in wanted:
                        unexpected += 1
                        continue
                    duplicates[item] += 1
                    try:
                        ms = float(row["median_ms"])
                        good_time = math.isfinite(ms) and ms > 0
                    except (ValueError, TypeError):
                        good_time = False
                    status = (row.get("pass") or "").strip().lower()
                    if not good_time or status in ("0", "0.0", "false"):
                        result = "failed"
                    elif checking and status not in ("1", "1.0", "true"):
                        result = "failed"
                    else:
                        result = "measured" if checking else "unverified"
                    # A failed duplicate cannot be erased by a later passing row.
                    if found.get(item) != "failed":
                        found[item] = result

        counts = Counter()
        for item in wanted:
            if item in found:
                reason = found[item]
            elif item in skipped.get(exp, set()):
                reason = "unsupported"
            elif item[0] in unavailable:
                reason = "unavailable"
            else:
                reason = "missing"
            counts[reason] += 1
            if reason not in ("measured", "unverified"):
                issues.append((exp, *item, reason))

        repeated = sum(n - 1 for n in duplicates.values() if n > 1)
        unexpected_count += unexpected + repeated
        failed_count += counts["failed"]
        missing_count += counts["missing"]
        partial_count += counts["unsupported"] + counts["unavailable"]
        unverified_count += counts["unverified"]
        summaries.append(
            f"{exp}: expected={len(wanted)} measured={counts['measured']} "
            f"unverified={counts['unverified']} unsupported={counts['unsupported']} "
            f"unavailable={counts['unavailable']} missing={counts['missing']} "
            f"failed={counts['failed']} unexpected={unexpected} duplicates={repeated}"
        )

    if missing_count or failed_count or unexpected_count:
        status = "INCOMPLETE"
    elif partial_count:
        status = "PARTIAL: requested configurations were unsupported or unavailable"
    elif unverified_count:
        status = "UNVERIFIED: correctness checks were disabled"
    else:
        status = "COMPLETE"
    report = "\n".join([f"Coverage: {status}",
                         f"Requested driver implementations: {plan['settings']['IMPLS']}", *summaries,
                         "Details: coverage_missing.csv; unsupported messages: skipped.log"])
    (directory / "coverage_summary.txt").write_text(report + "\n", encoding="utf-8")
    with (directory / "coverage_missing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("experiment", *FIELDS, "reason"))
        writer.writerows(sorted(issues))
    print(report, file=sys.stderr)
    return 1 if missing_count or failed_count or unexpected_count else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "check"))
    ap.add_argument("directory", type=Path)
    ap.add_argument("experiments", nargs="*")
    args = ap.parse_args()
    try:
        if args.command == "plan":
            save_plan(args.directory, args.experiments)
            return 0
        if args.experiments:
            ap.error("experiments are only used with plan")
        return check(args.directory)
    except (OSError, KeyError, ValueError, IndexError, json.JSONDecodeError) as exc:
        print(f"coverage check error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
