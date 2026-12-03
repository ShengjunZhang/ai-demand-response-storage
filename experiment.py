"""Inspect published values or prepare a separate, writable experiment directory."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summary():
    feasible = [r for r in rows("sizing_results.csv") if r["kind"] == "primary"
                and r["rigid_status"] == r["joint_status"] == "optimal"]
    med = statistics.median(100 * float(r["saving"]) / float(r["rigid_energy"]) for r in feasible)
    timing = rows("timing_results.csv")
    gaps = [r for r in timing if r["classification"] == "positive" or r["sorting_classification"] == "positive"]
    priority = sum(r["classification"] == "positive" for r in gaps)
    rolling = rows("rolling_scores.csv")
    print(f"Primary comparison: {len(feasible)} feasible; median capacity reduction {med:.1f}%")
    print(f"Call times: {len(timing)} settings; {len(gaps)} gaps; {len(gaps)-priority} closed by reordering; {priority} require more call work")
    for rule in sorted({r["rule"] for r in rolling}):
        scores = [r["pass_all"] == "True" for r in rolling if r["rule"] == rule]
        print(f"Fixed battery / {rule}: {sum(scores)} of {len(scores)} weeks passed")


def init(work, trace):
    design = json.loads((ROOT / "design.json").read_text())
    if trace and hashlib.sha256(trace.read_bytes()).hexdigest() != design["source_sha256"]:
        raise SystemExit("Trace checksum mismatch. Use the named upstream archive.")
    work.mkdir(parents=True, exist_ok=False)
    for name in ("scripts", "tests", "transition_assets"):
        (work / name).mkdir()
        (work / name / "__init__.py").touch()
    for p in sorted(ROOT.glob("*.py")):
        if p.name == "experiment.py":
            continue
        dest = "tests" if p.name.startswith("test_") else "transition_assets" if p.name.startswith("phase") else "scripts"
        shutil.copyfile(p, work / dest / p.name)
    config = work / "data/raw/phase109/design.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "design.json", config)
    for phase in (110, 111, 112, 113):
        phase_config = work / f"data/raw/phase{phase}/design.json"
        phase_config.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / f"design_{phase}.json", phase_config)
    ref = work / "outputs/phase112/run1/configurations.csv"
    ref.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "priority_reference.csv", ref)
    if trace:
        target = work / design["source_archive"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(trace, target)


def check_grid(work, full):
    sys.path.insert(0, str(work.resolve()))
    from scripts.run_phase109 import build
    from transition_assets.phase113_timing import shift_calls, solve_case, case_metrics, audit_case
    records = rows("timing_results.csv")
    if not full:
        records = [r for r in records if (int(r["week"]), int(r["first_call_hour"]), int(r["slack"]),
            float(r["response_fraction"]), float(r["power_fraction"]), int(r["gap"])) == (5,72,2,.1,.25,2)]
    if len(records) != (1134 if full else 1):
        raise ValueError("Unexpected configuration count")
    for r in records:
        gap = int(r["gap"])
        p,_ = build(int(r["week"]),int(r["slack"]),float(r["response_fraction"]),float(r["power_fraction"]),gap)
        p = shift_calls(p,int(r["first_call_hour"]),gap)
        result = solve_case(p)
        actual = case_metrics(p,result)
        audit_case(p,result)
        for key in ("classification", "sorting_classification"):
            if r[key] != actual[key]:
                raise ValueError((key, r["case_id"], actual[key], r[key]))
        for key in ("joint_energy","priority_energy","rigid_energy","electrical_energy","sorting_gap"):
            expected = float(r[key] or "nan")
            if not (math.isnan(expected) and math.isnan(actual[key])) and not math.isclose(expected, actual[key],abs_tol=2e-5):
                raise ValueError((key,r["case_id"],actual[key],expected))
    print(f"Recomputed and audited {len(records)} configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("summary")
    setup = sub.add_parser("init")
    setup.add_argument("work", type=Path)
    setup.add_argument("--trace", type=Path)
    ck = sub.add_parser("check-grid")
    ck.add_argument("work", type=Path)
    ck.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.action == "summary":
        summary()
    elif args.action == "init":
        init(args.work, args.trace)
    else:
        check_grid(args.work, args.full)
