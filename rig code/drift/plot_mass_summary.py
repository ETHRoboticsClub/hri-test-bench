"""Mean drift and mean settling times versus mass, with standard deviation.

Reads runs/history_drift.csv (creep) and runs/stabilisation.csv (settling
times), groups the runs by mass and plots mean +/- std for each mass.

    python plot_mass_summary.py
    python plot_mass_summary.py --abs                 # use |creep| instead of signed creep
    python plot_mass_summary.py --exclude drift_20261202_162605
    python plot_mass_summary.py --max-hold 200        # keep only runs with hold <= 200 s
"""
import argparse
import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).parent / "runs"


def read_table(path, first_col="run"):
    """Read the CSV table, skipping any preamble/footer lines around it."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(first_col + ","))
    block = []
    for l in lines[start:]:
        if not l.strip():
            break
        block.append(l)
    return list(csv.DictReader(io.StringIO("\n".join(block))))


def group_by_mass(rows, key):
    """-> sorted list of (mass, mean, std, n). std is 0 when n == 1."""
    groups = {}
    for m, v in rows:
        groups.setdefault(round(m, 1), []).append(v)
    out = []
    for m in sorted(groups):
        v = np.array(groups[m])
        std = v.std(ddof=1) if len(v) > 1 else 0.0
        out.append((m, v.mean(), std, len(v)))
    return out


def draw(ax, stats, label, color, marker="o", side=1):
    m, mean, std, n = (np.array(c) for c in zip(*stats))
    ax.errorbar(m, mean, yerr=std, fmt=marker, ls="none", color=color, capsize=4,
                lw=1.2, ms=6, label=label)
    for x, y, k in zip(m, mean, n):
        ax.annotate(f"n={k}", (x, y), textcoords="offset points", xytext=(9 * side, -3),
                    fontsize=7, color=color, ha="left" if side > 0 else "right")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abs", action="store_true", help="use absolute creep")
    ap.add_argument("--exclude", nargs="*", default=[], help="run names to ignore")
    ap.add_argument("--max-hold", type=float, default=None,
                    help="keep only runs whose load duration is <= this (s)")
    ap.add_argument("--max-creep", type=float, default=50.0,
                    help="ignore runs with |creep| above this (g), treated as failed (default 50)")
    ap.add_argument("--out", default=str(RUNS / "mass_summary.png"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    drift_rows = [r for r in read_table(RUNS / "history_drift.csv")
                  if r["run"] not in a.exclude
                  and (a.max_hold is None or float(r["hold_s"]) <= a.max_hold)]
    stab_rows = [r for r in read_table(RUNS / "stabilisation.csv")
                 if r["run"] not in a.exclude
                 and (a.max_hold is None or float(r["load_duration_s"]) <= a.max_hold)]

    bad = {r["run"] for r in drift_rows if abs(float(r["total_creep_g"])) > a.max_creep}
    if bad:
        print("ignored (|creep| > %g g): %s" % (a.max_creep, ", ".join(sorted(bad))))
    drift_rows = [r for r in drift_rows if r["run"] not in bad]
    stab_rows = [r for r in stab_rows if r["run"] not in bad]

    def creep(r):
        v = float(r["total_creep_g"])
        return abs(v) if a.abs else v

    drift = group_by_mass([(float(r["mass_g"]), creep(r)) for r in drift_rows], "creep")
    t_place = group_by_mass([(float(r["mass_g"]), float(r["t_place_s"])) for r in stab_rows], "p")
    t_rem = group_by_mass([(float(r["mass_g"]), float(r["t_removal_s"])) for r in stab_rows], "r")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    draw(ax1, drift, "mean creep ± std", "C0")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_xlabel("mass (g)")
    ax1.set_ylabel("|total creep| (g)" if a.abs else "total creep (g)")
    ax1.set_title("Average drift vs mass")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best")
    ax1.margins(x=0.1, y=0.25)

    draw(ax2, t_place, "after placement", "C1", "o", side=-1)
    draw(ax2, t_rem, "after removal", "C2", "s", side=1)
    ax2.set_xlabel("mass (g)")
    ax2.set_ylabel("stabilisation time (s)")
    ax2.set_title("Average stabilisation time vs mass")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left")
    ax2.margins(x=0.1, y=0.25)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.012, "Error bars = sample std (ddof=1); no bar when only one run at that mass",
             ha="center", fontsize=8, color="gray")
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")
    print(f"{'mass':>8} {'drift mean':>11} {'std':>8} {'n':>3}")
    for m, mu, s, n in drift:
        print(f"{m:8.1f} {mu:11.3f} {s:8.3f} {n:3d}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()


