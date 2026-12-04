"""
Plots the points sampled by measure_calib.py.

  Top    : full raw signal (samples.csv) with the recorded windows highlighted and labelled by mass.
  Bottom : the points themselves, raw_mean vs mass (error bars = raw_sem, light bars = raw_std).

Usage:
  python plot_points.py                      # latest run in runs/
  python plot_points.py runs/calib_2026...   # a given run
  options: --save out.png   (save instead of showing)
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from measure_calib import RUNS_DIR, load_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", help="run folder (default: latest in runs/)")
    ap.add_argument("--save", help="save the figure to this file instead of showing it")
    args = ap.parse_args()

    run_dir = args.run_dir
    if not run_dir:
        runs = sorted(glob.glob(os.path.join(RUNS_DIR, "calib_*")))
        if not runs:
            raise SystemExit("No run found in runs/")
        run_dir = runs[-1]

    pts = load_points(run_dir)
    data = np.loadtxt(os.path.join(run_dir, "samples.csv"), delimiter=",", skiprows=1)
    t, raw = data[:, 0], data[:, 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9.5), gridspec_kw=dict(height_ratios=[1, 1]))

    # ---- Top: raw signal + sampled windows
    ax1.plot(t, raw, color="0.7", lw=0.6, label="all samples")
    first = {"zero": True, "load": True}
    for p in pts:
        m = (t >= p["t_start"]) & (t <= p["t_end"])
        zero = p["kind"] == "zero"
        ax1.plot(t[m], raw[m], color="tab:green" if zero else "tab:blue", lw=0.8,
                 label=("zero points" if zero else "load points") if first[p["kind"]] else None)
        first[p["kind"]] = False
        ax1.annotate("0" if zero else f"{p['mass_g']:g} g", (0.5 * (p["t_start"] + p["t_end"]), p["raw_mean"]),
                     xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7, rotation=90)
    ax1.margins(y=0.25)                                  # headroom for the rotated labels
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("raw (counts)")
    ax1.set_title(f"Sampled points — {os.path.basename(os.path.normpath(run_dir))}", pad=12)
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.3)

    # ---- Bottom: every sampled point vs mass (repeats of one mass are spread side by side)
    span = 0.012 * max(p["mass_g"] for p in pts)           # half-width of the spread, in g
    seen = {}
    first2 = {"zero": True, "load": True}
    for p in pts:
        m = (t >= p["t_start"]) & (t <= p["t_end"])
        zero = p["kind"] == "zero"
        key = (p["kind"], p["mass_g"])
        k = seen[key] = seen.get(key, -1) + 1
        n_rep = sum(1 for q in pts if (q["kind"], q["mass_g"]) == key)
        x0 = p["mass_g"] + (k - (n_rep - 1) / 2) * 2 * span / max(n_rep, 1)
        # x inside the point = position in time, scaled to a narrow band
        frac = (t[m] - t[m][0]) / max(t[m][-1] - t[m][0], 1e-9)
        x = x0 + (frac - 0.5) * 1.6 * span / max(n_rep, 1)
        ax2.plot(x, raw[m], ".", ms=1.5, alpha=0.5, color="tab:green" if zero else "tab:blue",
                 label=("zero samples" if zero else "load samples") if first2[p["kind"]] else None)
        first2[p["kind"]] = False
        ax2.errorbar(x0, p["raw_mean"], yerr=p["raw_std"], fmt="_", color="k", ms=8, mew=1.2,
                     elinewidth=1.2, capsize=3, zorder=5)
    ax2.errorbar([], [], yerr=[], fmt="_", color="k", capsize=3, label="point mean ± std")
    ax2.set_xlabel("mass (g); repeats side by side, left to right = time order")
    ax2.set_ylabel("raw (counts)")
    ax2.set_title("All sampled points")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"Saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
