"""
Where to measure next: sequential experimental design for the load cell calibration.

Reads the points already recorded (runs/calib_*), and proposes the next masses to measure so
that the uncertainty of the fitted curve (epistemic fit term) shrinks as fast as possible per
minute of bench time.

Method (I-optimal design, greedy):
  - Information matrix  A = sum_i w_i v_i v_i^T  with v = [1, u, u^2, ...], u = x / scale and
    w_i = 1 / (point variance)  (same weights as fit_model.py).
  - The variance of the fitted curve at a mass g is  v_g^T A^-1 v_g.
  - Objective J = mean of that variance over the mass range of interest (--range).
  - For each candidate mass, J is recomputed as if one more point had been measured there.
    The candidate with the largest (J_before - J_after) / duration is picked, A is updated,
    and the process is repeated for --n picks.
  - The design uses degree (selected degree + 1, max 3) so that the picks also protect against
    model-form error (the other epistemic term).
  - Duration of a point = wait after placement + recording + return wait (from
    ../drift/runs/stabilisation.json, at --level), or defaults if it is not available.

What it can NOT reduce: hysteresis, zero drift and session-to-session spread are systematic
terms, they depend on the protocol, not on which mass you choose. The report therefore also
checks coverage: ascending vs descending points, replicates per mass, number of runs.

Usage:
  python suggest_next.py                                   # all runs/calib_*
  python suggest_next.py --masses 250,500,1000,1500,2000,2500    # weights you actually have
  python suggest_next.py --grid 50:2500:50 --range 100 2500 --n 8
  python suggest_next.py runs/calib_A runs/calib_B
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

from fit_model import collect, MAX_DEG, MODELS_DIR, RUNS_DIR

HERE = os.path.dirname(os.path.abspath(__file__))


# ============================================================ Helpers
def cluster_masses(m, tol=0.01):
    """Groups masses that differ by less than tol (relative), e.g. 341.0 and 341.2.
    Returns (cluster index per point, cluster representative masses)."""
    order = np.argsort(m)
    labels = np.zeros(len(m), dtype=int)
    reps, cur = [], 0
    start = m[order[0]]
    for k, i in enumerate(order):
        if m[i] > start * (1 + tol) + 1e-9:
            cur += 1
            start = m[i]
        labels[i] = cur
    for c in range(cur + 1):
        reps.append(float(np.mean(m[labels == c])))
    return labels, np.array(reps)


def between_placements(x, sem, labels, runs, direction, slope0):
    """Spread between repeated placements of the same mass (one-way ANOVA, g)."""
    groups = list(zip(runs, labels, direction))
    num, den = 0.0, 0
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) > 1:
            v = np.var(x[idx], ddof=1) - np.mean(sem[idx] ** 2)
            num += v * (len(idx) - 1)
            den += len(idx) - 1
    return float(np.sqrt(max(0.0, num / den))) * abs(slope0) if den else 0.0


def vander(u, deg):
    return np.vander(np.atleast_1d(u), deg + 1, increasing=True)


def objective(A, Vg, ridge):
    """Mean variance of the fitted curve over the grid."""
    Ai = np.linalg.inv(A + ridge * np.eye(A.shape[0]))
    return float(np.mean(np.einsum("ij,jk,ik->i", Vg, Ai, Vg)))


def point_time(mass, level, stab, stab_json, n_points, rate, d_place, d_removal):
    """Bench time for one point (s): wait after placement + recording + return wait."""
    if stab is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t_p, t_r = stab.wait_times(level, mass=mass, load_duration=40.0, path=stab_json)
            return t_p + n_points / rate + t_r
        except (ValueError, KeyError, OSError):
            pass
    return d_place + n_points / rate + d_removal


def load_stab(drift_dir):
    drift_dir = os.path.abspath(drift_dir)
    path = os.path.join(drift_dir, "runs", "stabilisation.json")
    if not os.path.exists(path):
        return None, path
    if drift_dir not in sys.path:
        sys.path.insert(0, drift_dir)
    try:
        import stabilisation
        return stabilisation, path
    except Exception:
        return None, path


def parse_grid(txt):
    a, b, s = (float(v) for v in txt.split(":"))
    return list(np.arange(a, b + 1e-9, s))


# ============================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run folders (default: all runs/calib_*)")
    ap.add_argument("--masses", help="available masses in g, comma separated (default: --grid)")
    ap.add_argument("--grid", default="100:2500:100", help="candidate masses START:STOP:STEP (g)")
    ap.add_argument("--range", type=float, nargs=2, default=[100.0, 2500.0], metavar=("LO", "HI"),
                    help="mass range where the uncertainty should be small (g)")
    ap.add_argument("--n", type=int, default=5, help="number of masses to suggest")
    ap.add_argument("--max-rep", type=int, default=2, help="max picks of the same mass")
    ap.add_argument("--deg", type=int, choices=[1, 2, 3], help="degree of the current model")
    ap.add_argument("--deg-design", type=int, choices=[1, 2, 3],
                    help="degree used for the design (default: model degree + 1, max 3)")
    ap.add_argument("--n-points", type=int, default=1000, help="samples recorded per mass")
    ap.add_argument("--rate", type=float, default=80.0, help="sample rate (Hz)")
    ap.add_argument("--level", default="95", choices=["95", "99", "99.9", "99.99"])
    ap.add_argument("--default-place", type=float, default=10.0)
    ap.add_argument("--default-removal", type=float, default=20.0)
    ap.add_argument("--drift-dir", default=os.path.join(HERE, "..", "drift"))
    args = ap.parse_args()

    run_dirs = args.runs or sorted(d for d in glob.glob(os.path.join(RUNS_DIR, "calib_*"))
                                   if os.path.isdir(d))
    rows, runs_info = collect(run_dirs)
    if len(rows) < 3:
        print("Not enough load points (at least 3). Run measure_calib.py first.")
        return
    x = np.array([r["x"] for r in rows])
    m = np.array([r["mass"] for r in rows])
    sem = np.array([r["sem"] for r in rows])
    std = np.array([r["std"] for r in rows])
    neff = np.array([r["n_eff"] for r in rows])
    n_pts = np.array([r["n"] for r in rows])
    direction = np.array([r["direction"] for r in rows])
    runs = [r["run"] for r in rows]
    labels, reps = cluster_masses(m)
    n_clusters = len(reps)

    # ---- Current state of the noise model and weights (same logic as fit_model.py)
    a_lin, b_lin = np.polyfit(x, m, 1)            # g = a·x + b  (also used to map mass -> x)
    slope0 = a_lin
    u_between = between_placements(x, sem, labels, runs, direction, slope0)
    var_pts = np.maximum((sem * slope0) ** 2 + u_between ** 2, 1e-12)
    std_g = std * abs(slope0)
    (a_n, b_n), *_ = np.linalg.lstsq(np.c_[np.ones_like(m), m], std_g, rcond=None)
    neff_ratio = float(np.median(neff / n_pts))

    deg = args.deg
    if deg is None:
        latest = os.path.join(MODELS_DIR, "latest.json")
        if os.path.exists(latest):
            with open(latest) as f:
                deg = json.load(f)["model"]["degree"]
        else:
            deg = 1
    deg_d = args.deg_design or min(MAX_DEG, deg + 1)
    deg_d = min(deg_d, max(1, n_clusters - 1))      # cannot design for more than the masses allow

    # ---- Candidates and evaluation grid
    cands = sorted(set(float(v) for v in (
        [float(v) for v in args.masses.split(",")] if args.masses else parse_grid(args.grid))))
    cands = [c for c in cands if 0 < c <= max(args.range[1], 1) * 1.05]
    grid = np.linspace(args.range[0], args.range[1], 60)
    x_of = lambda mass: (np.asarray(mass, dtype=float) - b_lin) / a_lin
    scale = float(max(np.max(np.abs(x)), np.max(np.abs(x_of(grid))), np.max(np.abs(x_of(cands)))))
    Vg = vander(x_of(grid) / scale, deg_d)
    Vx = vander(x / scale, deg_d)
    w = 1 / var_pts
    A = Vx.T @ (Vx * w[:, None])
    ridge = 1e-9 * float(np.trace(A)) / A.shape[0]

    stab, stab_json = load_stab(args.drift_dir)
    time_of = {c: point_time(c, args.level, stab, stab_json, args.n_points, args.rate,
                             args.default_place, args.default_removal) for c in cands}

    def cand_var(mass):
        """Variance (g²) of the mean of one new point at this mass (same model as the budget)."""
        s_noise = (a_n + b_n * mass) / np.sqrt(max(1.0, args.n_points * neff_ratio))
        return s_noise ** 2 + u_between ** 2

    # ---- Greedy selection
    J0 = objective(A, Vg, ridge)
    J, picks, count = J0, [], {}
    A_cur = A.copy()
    for _ in range(args.n):
        best = None
        for c in cands:
            if count.get(c, 0) >= args.max_rep:
                continue
            v = vander(x_of(c) / scale, deg_d)[0]
            A_new = A_cur + np.outer(v, v) / max(cand_var(c), 1e-12)
            J_new = objective(A_new, Vg, ridge)
            gain_per_min = (J - J_new) / (time_of[c] / 60)
            if best is None or gain_per_min > best[0]:
                best = (gain_per_min, c, A_new, J_new)
        if best is None:
            break
        _, c, A_cur, J_new = best
        picks.append(dict(mass=c, J_before=J, J_after=J_new, time_s=time_of[c]))
        count[c] = count.get(c, 0) + 1
        J = J_new

    # ---- Report: current state
    n_up = int(np.sum(direction > 0))
    n_dn = int(np.sum(direction < 0))
    print(f"\n=== Current data: {len(runs_info)} run(s), {len(rows)} load points, "
          f"{n_clusters} distinct masses ===")
    print(f"Current model degree {deg}; design degree {deg_d}; between-placement spread "
          f"{u_between:.3f} g; noise {a_n:.2f} + {b_n * 1000:.3f}·m[kg] g")
    print("\n mass (g) | placements | ascending | descending | runs")
    for c in range(n_clusters):
        k = labels == c
        print(f" {reps[c]:8.1f} | {int(k.sum()):10d} | {int(np.sum(direction[k] > 0)):9d} | "
              f"{int(np.sum(direction[k] < 0)):10d} | {len(set(np.array(runs)[k]))}")
    lo_cov, hi_cov = float(m.min()), float(m.max())
    print(f"\nCovered range: {lo_cov:.0f}–{hi_cov:.0f} g   (range of interest: "
          f"{args.range[0]:g}–{args.range[1]:g} g)")
    sig0 = 2 * np.sqrt(J0)
    print(f"Mean 2σ of the fitted curve over the range of interest: {sig0:.3f} g")

    # ---- Report: suggestions
    print(f"\n=== Suggested next measurements (greedy, up to {args.max_rep} per mass) ===")
    if not picks:
        print("No candidate masses in the range.")
    else:
        down_pass = n_dn < 0.3 * max(n_up, 1)
        print(" #  | mass (g) | 2σ fit after | gain      | time/pt  | note")
        for i, p in enumerate(picks, 1):
            note = []
            if p["mass"] < lo_cov * 0.95 or p["mass"] > hi_cov * 1.05:
                note.append("outside measured range")
            print(f" {i:2d} | {p['mass']:8g} | {2 * np.sqrt(p['J_after']):9.3f} g | "
                  f"{100 * (1 - p['J_after'] / p['J_before']):6.1f} %   | {p['time_s']:5.0f} s  | "
                  f"{', '.join(note)}")
        tot_t = sum(p["time_s"] for p in picks)
        print(f"\nAfter these {len(picks)} points: 2σ of the fit {sig0:.3f} → "
              f"{2 * np.sqrt(picks[-1]['J_after']):.3f} g   ({tot_t / 60:.1f} min of measurement)")
        order = sorted(picks, key=lambda p: p["mass"], reverse=down_pass)
        print("Suggested order: " + ", ".join(f"{p['mass']:g}" for p in order) +
              ("   (descending: do it as a DOWN pass)" if down_pass else "   (ascending)"))

    # ---- Report: protocol (what the design can not fix)
    print("\n=== Protocol checks (systematic terms) ===")
    notes = []
    if n_dn == 0:
        notes.append("No descending points: hysteresis cannot be estimated. Do a DOWN pass "
                     "(start from the largest mass and go down).")
    elif n_dn < 0.3 * n_up:
        notes.append(f"Only {n_dn} descending vs {n_up} ascending points: add a down pass.")
    few = [f"{reps[c]:.0f}" for c in range(n_clusters)
           if int(np.sum(labels == c)) < 3]
    if few:
        notes.append(f"Masses with fewer than 3 placements: {', '.join(few)} g "
                     "(needed for the between-placement spread).")
    if len(runs_info) < 2:
        notes.append("Only one run: the session-to-session term cannot be estimated. "
                     "Repeat a subset of masses on another day / after remounting the cell.")
    if len(runs_info) and all(ri["n_zeros"] < 3 for ri in runs_info):
        notes.append("Few zeros per run: use --tare-each, or place the final zero, so the "
                     "zero drift can be interpolated.")
    print("\n".join(f" - {n}" for n in notes) if notes else " - No obvious gaps.")

    # ---- Drift tests (settling-time models)
    print("\n=== Drift tests (settling-time models) ===")
    if os.path.exists(stab_json):
        with open(stab_json, encoding="utf-8") as f:
            doc = json.load(f)
        ms = [r["mass_g"] for r in doc.get("runs", [])]
        if ms:
            lo, hi = min(ms), max(ms)
            want = []
            if args.range[0] < lo * 0.9:
                want.append(args.range[0])
            if args.range[1] > hi * 1.1:
                want.append(args.range[1])
            print(f"Masses tested so far: {lo:g}–{hi:g} g ({len(ms)} runs).")
            if want:
                print("Prediction bounds are widest at the edges: run test_drift.py at "
                      + " and ".join(f"{v:g} g" for v in want) + " (outside the tested range).")
            else:
                print("The tested range covers the range of interest.")
            print("Also vary the load duration (e.g. 30 s and 2 min): it enters the removal model.")
    else:
        print("No stabilisation.json found: run test_drift.py and stabilisation.py first.")


if __name__ == "__main__":
    main()
