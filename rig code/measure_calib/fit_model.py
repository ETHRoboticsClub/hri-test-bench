"""
Calibration model from the points recorded by measure_calib.py, with an uncertainty budget
split into random, epistemic and systematic components.

Model: mass_g = f(x), polynomial of degree 1-3, with x = raw_mean - zero(t)
  zero(t) = linear interpolation in time between the zeros of the run (initial, [between], final)
  Fit = weighted least squares, weight of each point = 1 / (u_mean² + u_between²).
  Degree: leave-one-out error, a higher degree is kept only if at least 20 % better
  (or forced with --deg). A lack-of-fit F test checks whether the degree is sufficient.

Uncertainty budget (1σ, in g), for a force measured as the mean of n_avg samples:
  RANDOM
    noise(m)      single-sample noise, fitted as a + b·m, divided by sqrt(n_eff)
    between       spread between repeated placements of the same mass (one-way ANOVA)
  EPISTEMIC
    fit(m)        uncertainty of the fitted curve (coefficient covariance)
    model_form(m) difference between the selected degree and the next one (/√3)
  SYSTEMATIC (bounds, rectangular distribution -> /√3)
    hysteresis    half of the mean difference descending - ascending at the same mass
    zero_drift    drift of the zero during the session, not fully removed by the interpolation
    sessions(m)   spread of the sensitivity between runs (if several runs)
    reference     tolerance of the reference masses (--mass-tol, % or g)
  u(m) = sqrt(sum of squares) ;  U = 2·u  (≈ 95 %)

Usage:
  python fit_model.py                              # all runs/calib_*
  python fit_model.py runs/calib_A runs/calib_B    # selected runs
  python fit_model.py --deg 2 --mass-tol 0.01%     # degree forced, masses known to 0.01 %
  python fit_model.py --mass-tol 0.05              # masses known to ±0.05 g
Results in models/model_YYYYMMDD_HHMMSS/ (model.json, budget.csv, model.png) and models/latest.json

From another program:
  from fit_model import load_model
  to_newton, uncertainty = load_model("models/latest.json")
  F = to_newton(raw, raw_tare)                  # N
  u = uncertainty(F, n_avg=100)                 # dict of components in N, u["total"], u["U95"]
"""

import argparse
import glob
import json
import os
import shutil
from datetime import datetime

import numpy as np
from numpy.polynomial import Polynomial

from measure_calib import load_points

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
MODELS_DIR = os.path.join(HERE, "models")
G = 9.80665
MAX_DEG = 3
SQ3 = np.sqrt(3)


# ============================================================ Data
def collect(run_dirs):
    """All load points of all runs, with x corrected by the interpolated zero."""
    rows, runs_info = [], []
    for d in run_dirs:
        pts = load_points(d)
        zeros = [p for p in pts if p["kind"] == "zero"]
        loads = [p for p in pts if p["kind"] == "load"]
        if not zeros or not loads:
            print(f"  {os.path.basename(d)} skipped (no zero or no load)")
            continue
        tz = np.array([(z["t_start"] + z["t_end"]) / 2 for z in zeros])
        rz = np.array([z["raw_mean"] for z in zeros])
        drift_counts = float(rz.max() - rz.min()) if len(rz) > 1 else 0.0
        prev = 0.0
        prev_dir = +1
        for p in loads:
            tm = (p["t_start"] + p["t_end"]) / 2
            z = float(np.interp(tm, tz, rz))
            m = p["mass_g"]
            # Direction of the load history: coming from a lower (+1, ascending) or
            # higher (-1, descending) previous mass. Same mass -> same as before.
            direction = +1 if m > prev else (-1 if m < prev else prev_dir)
            prev, prev_dir = m, direction
            rows.append(dict(run=os.path.basename(d), mass=m, x=p["raw_mean"] - z,
                             std=p["raw_std"], sem=p["raw_sem"], n=p["n"], n_eff=p["n_eff"],
                             direction=direction, t=tm))
        runs_info.append(dict(run=os.path.basename(d), n_loads=len(loads), n_zeros=len(zeros),
                              zero_drift_counts=drift_counts,
                              interpolated=len(zeros) > 1))
    return rows, runs_info


# ============================================================ Weighted polynomial fit
class PolyFit:
    """mass = sum c_i u^i with u = x / scale (scaled for numerical conditioning)."""

    def __init__(self, x, m, var_m, deg):
        self.deg = deg
        self.scale = float(np.max(np.abs(x))) or 1.0
        u = x / self.scale
        X = np.vander(u, deg + 1, increasing=True)
        w = 1 / var_m
        A = X.T @ (X * w[:, None])
        self.c = np.linalg.solve(A, X.T @ (w * m))
        resid = m - X @ self.c
        dof = len(m) - (deg + 1)
        self.chi2_red = float(np.sum(w * resid ** 2) / dof) if dof > 0 else float("nan")
        # Covariance, inflated if the scatter is larger than the stated uncertainties
        self.cov = np.linalg.inv(A) * max(1.0, self.chi2_red if np.isfinite(self.chi2_red) else 1.0)
        self.resid = resid

    def __call__(self, x):
        return np.vander(np.atleast_1d(x) / self.scale, self.deg + 1, increasing=True) @ self.c

    def sigma(self, x):
        V = np.vander(np.atleast_1d(x) / self.scale, self.deg + 1, increasing=True)
        return np.sqrt(np.einsum("ij,jk,ik->i", V, self.cov, V))

    def deriv(self, x):
        return Polynomial(self.c).deriv()(np.atleast_1d(x) / self.scale) / self.scale

    def coef_g(self):
        """Coefficients in x (not scaled), compatible with calibration_loadcell.load_calibration."""
        return [float(c / self.scale ** i) for i, c in enumerate(self.c)]


def loo_rmse(x, m, var_m, deg):
    err = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i
        if k.sum() < deg + 2:
            return float("nan")
        err.append(PolyFit(x[k], m[k], var_m[k], deg)(x[i])[0] - m[i])
    return float(np.sqrt(np.mean(np.square(err))))


def lack_of_fit(fit, x, m, var_m, groups):
    """F test: is the residual scatter between groups (run, mass, direction) larger than the
    pure error of the replicates? p < 0.05 -> systematic deviation not in the model."""
    from scipy.stats import f as fdist
    w = 1 / var_m
    ss_pe, df_pe = 0.0, 0
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) > 1:
            mean_x = np.average(x[idx], weights=w[idx])
            slope = fit.deriv(mean_x)[0]
            ss_pe += float(np.sum(w[idx] * ((x[idx] - mean_x) * slope) ** 2))
            df_pe += len(idx) - 1
    ss_res = float(np.sum(w * fit.resid ** 2))
    df_res = len(m) - (fit.deg + 1)
    ss_lof, df_lof = ss_res - ss_pe, df_res - df_pe
    if df_pe <= 0 or df_lof <= 0 or ss_pe <= 0:
        return None
    F = (ss_lof / df_lof) / (ss_pe / df_pe)
    return dict(F=float(F), p=float(1 - fdist.cdf(F, df_lof, df_pe)), df_lof=df_lof, df_pe=df_pe)


# ============================================================ Main analysis
def build_model(run_dirs, deg=None, mass_tol=None, show=True):
    import matplotlib.pyplot as plt

    rows, runs_info = collect(run_dirs)
    if len(rows) < 3:
        print("Not enough load points (at least 3).")
        return None
    x = np.array([r["x"] for r in rows])
    m = np.array([r["mass"] for r in rows])
    sem = np.array([r["sem"] for r in rows])
    std = np.array([r["std"] for r in rows])
    neff = np.array([r["n_eff"] for r in rows])
    direction = np.array([r["direction"] for r in rows])
    runs = [r["run"] for r in rows]
    n_masses = len(set(m))

    # ---- 1) Preliminary fit (degree 1, unweighted) -> slope to convert counts -> g
    slope0 = np.polyfit(x, m, 1)[0]

    # ---- 2) Random: spread between placements of the same mass (one-way ANOVA)
    # Groups = same run, same mass AND same direction, so that hysteresis and differences
    # between sessions are not counted as random
    groups = [(rr, mm, dd) for rr, mm, dd in zip(runs, m, direction)]
    within, between_sq = [], []
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) > 1:
            var_means = np.var(x[idx], ddof=1)
            between_sq.append((var_means - np.mean(sem[idx] ** 2), len(idx) - 1))
    if between_sq:
        num = sum(v * dof for v, dof in between_sq)
        den = sum(dof for _, dof in between_sq)
        u_between = float(np.sqrt(max(0.0, num / den))) * abs(slope0)
    else:
        u_between = None

    # ---- 3) Weighted fits of degree 1..3, selection
    var_m = (sem * slope0) ** 2 + (u_between or 0.0) ** 2
    var_m = np.maximum(var_m, 1e-12)
    fits, loos = {}, {}
    for d in range(1, MAX_DEG + 1):
        if n_masses < d + 2:
            break
        fits[d] = PolyFit(x, m, var_m, d)
        loos[d] = loo_rmse(x, m, var_m, d)
    if not fits:
        print(f"Only {n_masses} different mass(es): at least 3 are needed.")
        return None
    if deg is None:
        deg = 1
        for d in sorted(fits):
            if d > deg and np.isfinite(loos[d]) and loos[d] < 0.8 * loos[deg]:
                deg = d
    if deg not in fits:
        print(f"Degree {deg} impossible with {n_masses} masses -> degree 1")
        deg = 1
    fit = fits[deg]
    lof = lack_of_fit(fit, x, m, var_m, groups)

    # ---- 4) Components
    # Random noise: single-sample std in g vs mass, a + b·m
    std_g = std * np.abs(fit.deriv(x))
    (a_n, b_n), *_ = np.linalg.lstsq(np.c_[np.ones_like(m), m], std_g, rcond=None)
    neff_ratio = float(np.median(neff / np.array([r["n"] for r in rows])))   # n_eff / n

    # Epistemic model form: selected degree vs next degree (or previous)
    alt = deg + 1 if deg + 1 in fits else (deg - 1 if deg - 1 in fits else None)

    # Systematic: hysteresis = half of mean (descending - ascending) at the same mass
    pred = fit(x)
    res = pred - m
    diffs = []
    for mass in set(m):
        up = res[(m == mass) & (direction > 0)]
        dn = res[(m == mass) & (direction < 0)]
        if len(up) and len(dn):
            diffs.append((mass, float(dn.mean() - up.mean())))
    hyst = float(np.mean([abs(dv) for _, dv in diffs]) / 2) if diffs else None
    hyst_rel = (float(np.mean([abs(dv) / mm for mm, dv in diffs]) / 2) if diffs else None)

    # Systematic: zero drift. With interpolation between zeros, the remaining error is at most
    # ~half the drift between consecutive zeros; without interpolation (1 zero), unknown.
    drift_g = max((ri["zero_drift_counts"] for ri in runs_info), default=0.0) * abs(slope0)
    zero_bound = drift_g / 2

    # Systematic: between sessions (relative sensitivity spread)
    gains = []
    for run in sorted(set(runs)):
        idx = [i for i, rr in enumerate(runs) if rr == run]
        if len(set(m[idx])) >= 2:
            gains.append(np.polyfit(x[idx], m[idx], 1)[0])
    sess_rel = float(np.std(gains, ddof=1) / abs(np.mean(gains))) if len(gains) >= 2 else None

    # Systematic: reference masses
    ref_abs, ref_rel = 0.0, 0.0
    if mass_tol:
        if str(mass_tol).endswith("%"):
            ref_rel = float(str(mass_tol)[:-1]) / 100
        else:
            ref_abs = float(mass_tol)

    model = dict(
        deg=deg, scale=fit.scale, c_scaled=fit.c.tolist(), cov_scaled=fit.cov.tolist(),
        coef_g=fit.coef_g(),
        alt=dict(deg=alt, scale=fits[alt].scale, c_scaled=fits[alt].c.tolist()) if alt else None,
        noise=dict(a=float(a_n), b=float(b_n), neff_over_n=neff_ratio),
        between_g=u_between, hysteresis_g=hyst, hysteresis_rel=hyst_rel,
        zero_bound_g=zero_bound, sessions_rel=sess_rel,
        reference_abs_g=ref_abs, reference_rel=ref_rel,
        mass_range_g=[float(m.min()), float(m.max())],
    )

    def budget(mass, n_avg=1):
        xm = invert(model, mass)
        f = PolyFit.__new__(PolyFit)
        f.deg, f.scale, f.c, f.cov = deg, fit.scale, fit.c, fit.cov
        comp = {}
        n_eff_avg = max(1.0, n_avg * neff_ratio)
        comp["random_noise"] = (a_n + b_n * mass) / np.sqrt(n_eff_avg)
        comp["random_between"] = u_between or 0.0
        comp["epistemic_fit"] = float(f.sigma(xm)[0])
        if alt:
            fa = fits[alt]
            comp["epistemic_model_form"] = abs(float(fa(xm)[0] - f(xm)[0])) / SQ3
        else:
            comp["epistemic_model_form"] = 0.0
        if hyst_rel is not None:
            comp["systematic_hysteresis"] = hyst_rel * mass / SQ3
        else:
            comp["systematic_hysteresis"] = 0.0
        comp["systematic_zero_drift"] = zero_bound / SQ3
        comp["systematic_sessions"] = (sess_rel or 0.0) * mass / SQ3
        comp["systematic_reference"] = (ref_abs + ref_rel * mass) / SQ3
        rnd = np.sqrt(comp["random_noise"] ** 2 + comp["random_between"] ** 2)
        epi = np.hypot(comp["epistemic_fit"], comp["epistemic_model_form"])
        sysv = np.sqrt(sum(v ** 2 for k, v in comp.items() if k.startswith("systematic")))
        comp.update(random=float(rnd), epistemic=float(epi), systematic=float(sysv))
        comp["total"] = float(np.sqrt(rnd ** 2 + epi ** 2 + sysv ** 2))
        comp["U95"] = 2 * comp["total"]
        return {k: float(v) for k, v in comp.items()}

    # ---- 5) Report
    print(f"\n=== Model from {len(runs_info)} run(s), {len(rows)} load points, {n_masses} masses ===")
    for ri in runs_info:
        print(f"   {ri['run']}: {ri['n_loads']} loads, {ri['n_zeros']} zeros, "
              f"zero drift {ri['zero_drift_counts'] * abs(slope0):.3f} g")
    print("\n deg | LOO RMSE (g) | reduced χ²")
    for d in fits:
        tag = "  <- selected" if d == deg else ""
        print(f"  {d}  | {loos[d]:12.4f} | {fits[d].chi2_red:9.2f}{tag}")
    if lof:
        verdict = ("systematic structure not captured by the model (degree too low, hysteresis "
                   "or differences between sessions: see their components below)"
                   if lof["p"] < 0.05 else "no systematic deviation detected")
        print(f"Lack-of-fit test: F = {lof['F']:.2f}, p = {lof['p']:.3f}  -> {verdict}")
    else:
        print("Lack-of-fit test: not possible (repeat some masses to get replicates)")
    print(f"\nSensitivity at 0: {1 / fit.deriv(0.0)[0]:.3f} counts/g")
    print(f"Noise (1 sample): {a_n:.3f} + {b_n * 1000:.4f}·m[kg] g ; n_eff/n = {neff_ratio:.2f}")
    print(f"Between placements: {u_between:.3f} g" if u_between is not None
          else "Between placements: unknown (repeat some masses in the same direction)")
    print(f"Hysteresis: ±{hyst_rel * 100:.4f} % of the load" if hyst_rel is not None
          else "Hysteresis: unknown (measure some masses going up AND going down)")
    if sess_rel is not None:
        print(f"Sensitivity spread between sessions: {sess_rel * 100:.4f} %")

    grid = [100, 250, 500, 1000, 1500, 2000, 2500]
    keys = ["random", "epistemic", "systematic", "total", "U95"]
    print(f"\nUncertainty budget (1σ, g) — single sample (n_avg = 1) and mean of 1000 samples:")
    print("  mass (g) | " + " | ".join(f"{k:>10s}" for k in keys) + " | U95 (1000)")
    lines = []
    for mg in grid:
        b1, b1000 = budget(mg, 1), budget(mg, 1000)
        ext = "*" if not m.min() <= mg <= m.max() else " "
        print(f"  {mg:7d}{ext} | " + " | ".join(f"{b1[k]:10.3f}" for k in keys) + f" | {b1000['U95']:10.3f}")
        lines.append(dict(mass_g=mg, n_avg=1, **b1))
        lines.append(dict(mass_g=mg, n_avg=1000, **b1000))
    print("  * outside the measured range (extrapolation)")
    b = budget(float(np.median(m)), 1000)
    dom = max((k for k in b if k.startswith(("random_", "epistemic_", "systematic_"))), key=lambda k: b[k])
    print(f"Dominant component at {np.median(m):.0f} g (mean of 1000 samples): {dom}")

    # ---- 6) Save
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(MODELS_DIR, f"model_{stamp}")
    os.makedirs(out, exist_ok=True)
    doc = dict(
        generated_at=stamp, runs=[ri["run"] for ri in runs_info],
        model=dict(type="polynomial", degree=deg, coef_g=fit.coef_g(),
                   input="x = raw - raw_tare (raw_tare = mean of the empty cell, redo every session)",
                   output="mass_g = sum(coef_g[i] * x**i) ; force_N = mass_g / 1000 * 9.80665"),
        uncertainty_model=model,
        fit_quality=dict(loo_rmse_g={str(d): v for d, v in loos.items()},
                         chi2_red={str(d): fits[d].chi2_red for d in fits}, lack_of_fit=lof),
        budget_table=lines,
        usage="from fit_model import load_model ; to_newton, uncertainty = load_model(path) ; "
              "F = to_newton(raw, raw_tare) ; u = uncertainty(F, n_avg=100)",
    )
    with open(os.path.join(out, "model.json"), "w") as f:
        json.dump(doc, f, indent=2)
    with open(os.path.join(out, "budget.csv"), "w") as f:
        cols = list(lines[0].keys())
        f.write(",".join(cols) + "\n")
        for ln in lines:
            f.write(",".join(f"{ln[c]:.6g}" for c in cols) + "\n")
    shutil.copy(os.path.join(out, "model.json"), os.path.join(MODELS_DIR, "latest.json"))

    # ---- 7) Plots
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    for dd, c, lab in ((+1, "C0", "ascending"), (-1, "C3", "descending")):
        k = direction == dd
        ax.errorbar(m[k], res[k], yerr=np.sqrt(var_m[k]), fmt="o", ms=4, capsize=3, color=c, label=lab)
    xs = np.linspace(x.min(), x.max(), 200)
    band = fit.sigma(xs)
    ax.fill_between(fit(xs), -2 * band, 2 * band, color="0.8", label="±2σ fit (epistemic)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Mass (g)")
    ax.set_ylabel("Residual (g)")
    ax.set_title(f"Residuals — degree {deg}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(m, std_g, "o", label="points")
    mm = np.linspace(0, max(2500, m.max()), 100)
    ax.plot(mm, a_n + b_n * mm, "k-", lw=1, label="a + b·m")
    ax.set_xlabel("Mass (g)")
    ax.set_ylabel("σ single sample (g)")
    ax.set_title("Noise vs mass")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax, n_avg in ((axes[1, 0], 1), (axes[1, 1], 1000)):
        bs = [budget(v, n_avg) for v in mm]
        for k, st in (("random", "-"), ("epistemic", "-"), ("systematic", "-"), ("total", "k-")):
            if st == "k-":
                ax.plot(mm, [b_[k] for b_ in bs], "k-", lw=2, label=k)
            else:
                ax.plot(mm, [b_[k] for b_ in bs], st, lw=1.5, label=k)
        for k in ("systematic_hysteresis", "systematic_zero_drift", "epistemic_fit"):
            ax.plot(mm, [b_[k] for b_ in bs], ":", lw=1, label=k)
        ax.axvspan(m.min(), m.max(), color="0.93", zorder=0)
        ax.set_xlabel("Mass (g)")
        ax.set_ylabel("u (1σ, g)")
        ax.set_title(f"Uncertainty budget, mean of {n_avg} sample(s)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    fig.savefig(os.path.join(out, "model.png"), dpi=150)
    print(f"\nModel saved in {out}/ (model.json, budget.csv, model.png) and {MODELS_DIR}/latest.json")
    if show:
        plt.show()
    return out


def invert(model, mass):
    """x such that f(x) = mass (Newton, starting from the linear term)."""
    c = np.array(model["c_scaled"])
    s = model["scale"]
    p = Polynomial(c)
    dp = p.deriv()
    u = (mass - c[0]) / c[1]
    for _ in range(30):
        u -= (p(u) - mass) / dp(u)
    return u * s


# ============================================================ Use elsewhere
def load_model(path=os.path.join(MODELS_DIR, "latest.json")):
    """Returns (to_newton, uncertainty):
         to_newton(raw, raw_tare)   -> force in N
         uncertainty(F_N, n_avg=1)  -> dict of 1σ components in N (random, epistemic, systematic,
                                       their sub-components, total, U95)."""
    with open(path) as f:
        doc = json.load(f)
    coef = doc["model"]["coef_g"]
    um = doc["uncertainty_model"]
    poly = Polynomial(coef)
    cs, cov, s = np.array(um["c_scaled"]), np.array(um["cov_scaled"]), um["scale"]
    alt = um.get("alt")

    def to_newton(raw, raw_tare):
        return poly(np.asarray(raw, dtype=float) - raw_tare) / 1000 * G

    def uncertainty(F_N, n_avg=1):
        mass = abs(float(F_N)) * 1000 / G
        u = invert(um, mass) / s
        v = u ** np.arange(len(cs))
        c = {}
        c["random_noise"] = (um["noise"]["a"] + um["noise"]["b"] * mass) / np.sqrt(
            max(1.0, n_avg * um["noise"]["neff_over_n"]))
        c["random_between"] = um["between_g"] or 0.0
        c["epistemic_fit"] = float(np.sqrt(v @ cov @ v))
        if alt:
            ua = invert(um, mass) / alt["scale"]
            c["epistemic_model_form"] = abs(float(Polynomial(alt["c_scaled"])(ua)) - mass) / SQ3
        else:
            c["epistemic_model_form"] = 0.0
        c["systematic_hysteresis"] = (um["hysteresis_rel"] or 0.0) * mass / SQ3
        c["systematic_zero_drift"] = um["zero_bound_g"] / SQ3
        c["systematic_sessions"] = (um["sessions_rel"] or 0.0) * mass / SQ3
        c["systematic_reference"] = (um["reference_abs_g"] + um["reference_rel"] * mass) / SQ3
        rnd = np.hypot(c["random_noise"], c["random_between"])
        epi = np.hypot(c["epistemic_fit"], c["epistemic_model_form"])
        sysv = np.sqrt(sum(val ** 2 for k, val in c.items() if k.startswith("systematic")))
        c.update(random=rnd, epistemic=epi, systematic=sysv)
        c["total"] = float(np.sqrt(rnd ** 2 + epi ** 2 + sysv ** 2))
        c["U95"] = 2 * c["total"]
        return {k: float(val) / 1000 * G for k, val in c.items()}

    return to_newton, uncertainty


# ============================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run folders (default: all runs/calib_*)")
    ap.add_argument("--deg", type=int, choices=[1, 2, 3], help="force the degree")
    ap.add_argument("--mass-tol", help="tolerance of the reference masses: '0.05' (g) or '0.01%%'")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    dirs = args.runs or sorted(d for d in glob.glob(os.path.join(RUNS_DIR, "calib_*")) if os.path.isdir(d))
    if not dirs:
        print("No run found. Record points with measure_calib.py first.")
        return
    build_model(dirs, args.deg, args.mass_tol, show=not args.no_plot)


if __name__ == "__main__":
    main()
