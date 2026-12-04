"""
Clean up failed runs in runs/.

A run is considered failed if:
  - Drift test (drift_*): duration < --min-duration s (default 120), or fewer than
    --min-points samples (default 2000), or no removal detected, or missing files.
  - Calibration (YYYYMMDD_HHMMSS): fewer than --min-loads load points (default 3),
    or no calibration.json, or missing files.

By default the script only LISTS (nothing is modified).
  python clean_runs.py                    -> shows what would be cleaned
  python clean_runs.py --apply            -> moves failed runs to runs/_trash/
                                             and removes their lines from the history files
  python clean_runs.py --empty-trash      -> permanently deletes runs/_trash/
Options: --min-duration 120 --min-points 2000 --min-loads 3
"""

import argparse
import csv
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
TRASH = os.path.join(RUNS_DIR, "_trash")
CALIB_RE = re.compile(r"^\d{8}_\d{6}$")


def read_samples_info(path):
    """Number of points and duration of a samples.csv (without loading it all in memory)."""
    n, first, last = 0, None, None
    with open(path) as f:
        next(f, None)                       # header
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            if first is None:
                first = line
            last = line
    if n < 2:
        return n, 0.0
    try:
        duration = float(last.split(",")[0]) - float(first.split(",")[0])
    except ValueError:
        duration = 0.0
    return n, duration


def check_drift(d, args):
    samples = os.path.join(d, "samples.csv")
    events = os.path.join(d, "events.json")
    if not os.path.exists(samples):
        return "samples.csv missing"
    n, dur = read_samples_info(samples)
    if n < args.min_points:
        return f"{n} points (< {args.min_points})"
    if dur < args.min_duration:
        return f"duration {dur:.0f} s (< {args.min_duration:.0f} s)"
    if not os.path.exists(events):
        return "events.json missing"
    try:
        with open(events) as f:
            ev = json.load(f)
    except (json.JSONDecodeError, OSError):
        return "events.json unreadable"
    if "t_off" not in ev:
        return "no removal detected (interrupted run)"
    if ev.get("t_off", 0) - ev.get("t_on", 0) < 5:
        return f"hold of {ev['t_off'] - ev['t_on']:.1f} s (false removal)"
    return None


def check_calib(d, args):
    pts = os.path.join(d, "points.csv")
    if not os.path.exists(pts):
        return "points.csv missing"
    with open(pts) as f:
        rows = list(csv.DictReader(f))
    n_loads = sum(r.get("kind") == "load" for r in rows)
    if n_loads < args.min_loads:
        return f"{n_loads} load points (< {args.min_loads})"
    if not os.path.exists(os.path.join(d, "calibration.json")):
        return "calibration.json missing (analysis not done)"
    return None


def clean_history(path, removed):
    """Removes the lines of deleted runs from the history (backup saved as .bak)."""
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return 0
    header, body = rows[0], rows[1:]
    keep = [r for r in body if r and r[0] not in removed]
    n_removed = len(body) - len(keep)
    if n_removed:
        shutil.copy(path, path + ".bak")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(keep)
    return n_removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="move failed runs to the trash")
    ap.add_argument("--empty-trash", action="store_true", help="permanently empty the trash")
    ap.add_argument("--min-duration", type=float, default=120.0)
    ap.add_argument("--min-points", type=int, default=2000)
    ap.add_argument("--min-loads", type=int, default=3)
    args = ap.parse_args()

    if args.empty_trash:
        if not os.path.isdir(TRASH):
            print("Trash is empty.")
            return
        items = os.listdir(TRASH)
        print(f"{len(items)} run(s) in the trash: {', '.join(items)}")
        if input("Delete PERMANENTLY? (yes/no): ").strip().lower() == "yes":
            shutil.rmtree(TRASH)
            print("Trash emptied.")
        else:
            print("Cancelled.")
        return

    if not os.path.isdir(RUNS_DIR):
        print(f"No runs folder found at {RUNS_DIR}")
        return

    bad, good = [], []
    for name in sorted(os.listdir(RUNS_DIR)):
        d = os.path.join(RUNS_DIR, name)
        if not os.path.isdir(d) or name.startswith("_"):
            continue
        if name.startswith("drift_"):
            reason = check_drift(d, args)
        elif CALIB_RE.match(name):
            reason = check_calib(d, args)
        else:
            continue
        (bad if reason else good).append((name, reason))

    print(f"\nValid runs: {len(good)}")
    for name, _ in good:
        print(f"   ok   {name}")
    print(f"\nFailed runs: {len(bad)}")
    for name, reason in bad:
        print(f"   ✗    {name:28s} {reason}")

    if not bad:
        print("\nNothing to clean.")
        return
    if not args.apply:
        print("\n(Dry run: nothing was modified. Run again with --apply to clean up.)")
        return

    os.makedirs(TRASH, exist_ok=True)
    removed = set()
    for name, _ in bad:
        dst = os.path.join(TRASH, name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.move(os.path.join(RUNS_DIR, name), dst)
        removed.add(name)
    n1 = clean_history(os.path.join(RUNS_DIR, "history_drift.csv"), removed)
    n2 = clean_history(os.path.join(RUNS_DIR, "history.csv"), removed)
    print(f"\n{len(removed)} run(s) moved to {TRASH}/")
    if n1 or n2:
        print(f"{n1 + n2} line(s) removed from the history files (.bak backup next to them)")
    print("Check the trash, then: python clean_runs.py --empty-trash")


if __name__ == "__main__":
    main()
