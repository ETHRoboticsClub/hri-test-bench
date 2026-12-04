"""
Settling times from the drift tests (runs/drift_*), with Student statistics.

1) For EACH run we measure:
   - t_place   : time between placement (crossing 50 % of the jump) and stabilisation under load
   - t_removal : time between removal and stabilisation at zero (= wait before a new measurement)

   Stability criterion (sliding window of --window s on the raw points):
     band  : band_min < mean(window) - final_value < band_max
     slope : |slope of the linear regression over the window| < --slope (g/s)
   Depending on --criterion: "band+slope" (default), "band", "slope", or "noise" (band = ±3 x noise).
   Slope "auto" (default) = 1.5 x the 99.5th percentile of |slope| over the stable end of the phase.
   The criterion must hold for at least --hold s (default 10 s).
   Final value = median of the last 20 % of the phase (under load, or after removal).

2) Model of the time as a function of mass (and of load duration for the removal):
     constant            t = a
     log-mass            t = a + b·ln(mass)
     mass                t = a + b·mass
     log-mass+duration   t = a + b·ln(mass) + c·ln(load duration)   (removal only)
   --model auto (default) picks the one with the smallest leave-one-out error (the simplest within 10 %).
   Student prediction bounds at 95 %, 99 %, 99.9 %, 99.99 % for a given mass:
     bound(p) = t̂(x0) + t(p, n-k)·sqrt(s²·(1 + x0ᵀ(XᵀX)⁻¹x0))
   = duration below which a NEW run at this mass settles with probability p.
   Runs with several different masses (and load durations) are needed. Requires scipy.

Usage:
  python stabilisation.py                                  # band ±0.5 g + automatic slope
  python stabilisation.py --band -0.5 0.5 --slope 0.1      # explicit
  python stabilisation.py --band 0.3                       # symmetric band ±0.3 g
  python stabilisation.py --criterion band --band -1 0.5   # band only, asymmetric
  python stabilisation.py --window 2 --hold 10
  python stabilisation.py --model log-mass                 # force a model
  python stabilisation.py runs/drift_A runs/drift_B        # selected runs
From another program:
  from stabilisation import wait_times
  t_place, t_removal = wait_times("99.9", mass=1500, load_duration=30)
Results: runs/stabilisation.csv, runs/stabilisation.json and runs/stabilisation.png
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

try:
    from scipy.stats import t as student_t
except ImportError:
    raise SystemExit("scipy is required:  python -m pip install scipy")

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
LEVELS = (0.95, 0.99, 0.999, 0.9999)   # levels of the prediction bounds (one-sided)


# ============================================================ Tools
def load_run(d):
    with open(os.path.join(d, "events.json")) as f:
        ev = json.load(f)
    data = np.loadtxt(os.path.join(d, "samples.csv"), delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1], ev


def rolling_mean_slope(t, y, n):
    """Mean and slope (linear regression) over a centred window of n points.
    Computed with cumulative sums: fast even on long runs. Edges = nan."""
    N = len(y)
    mean = np.full(N, np.nan)
    slope = np.full(N, np.nan)
    if N < n or n < 3:
        return mean, slope
    tc = t - t[0]

    def cs(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    St, Sy, Stt, Sty = cs(tc), cs(y), cs(tc * tc), cs(tc * y)
    i = np.arange(N - n + 1)
    st, sy = St[i + n] - St[i], Sy[i + n] - Sy[i]
    stt, sty = Stt[i + n] - Stt[i], Sty[i + n] - Sty[i]
    h = n // 2
    mean[i + h] = sy / n
    slope[i + h] = (n * sty - st * sy) / (n * stt - st ** 2)
    return mean, slope


def first_stable(tt, ok, t0, hold_s):
    """First instant (from t0) after which ok stays true for >= hold_s
    (or until the end of the data). None if never."""
    if not ok.any():
        return None
    idx = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for a, b in zip(idx[::2], idx[1::2] - 1):
        if tt[b] - tt[a] >= hold_s or b == len(tt) - 1:
            return float(tt[a] - t0)
    return None


# ============================================================ Analysis of one run
def phase(tt, y, t0, args, fs):
    """Analyse one phase (under load or after removal). Returns t_stab, info."""
    n = max(3, int(round(args.window * fs)))
    mean, slope = rolling_mean_slope(tt, y, n)
    dur = tt[-1] - t0
    tail = tt >= t0 + 0.8 * dur
    final = float(np.nanmedian(mean[tail]))
    # Single-sample noise, robust estimator (insensitive to occasional vibrations):
    # MAD of successive differences
    dy = np.diff(y[tail])
    noise = float(1.4826 * np.median(np.abs(dy - np.median(dy))) / np.sqrt(2))
    slope_noise = noise * np.sqrt(12 / n) / args.window      # σ of the slope due to noise (g/s)

    err = mean - final
    if args.criterion == "noise":
        lo, hi = -3 * noise / np.sqrt(n), 3 * noise / np.sqrt(n)
    else:
        lo, hi = args.band
    in_band = (err > lo) & (err < hi)
    # Slope threshold: imposed, or "auto" = 1.5 x the 99.5th percentile of |slope| observed at the end
    # of the phase (stable signal) -> adapts to the real noise, including its slow variations
    if args.slope == "auto":
        tail_slope = np.abs(slope[tail])
        tail_slope = tail_slope[~np.isnan(tail_slope)]
        slope_max = 1.5 * float(np.percentile(tail_slope, 99.5)) if len(tail_slope) else 4 * slope_noise
    else:
        slope_max = float(args.slope)
    flat = np.abs(slope) < slope_max

    if args.criterion == "slope":
        ok = flat
    elif args.criterion in ("band", "noise"):
        ok = in_band
    else:
        ok = in_band & flat
    ok &= ~np.isnan(mean)

    t_stab = first_stable(tt, ok, t0, min(args.hold, 0.5 * dur))
    return t_stab, dict(final=final, noise=noise, slope_noise=slope_noise, lo=lo, hi=hi,
                        slope_max=slope_max, t=tt - t0, err=err, slope=slope)


def analyse_run(d, args):
    t, raw, ev = load_run(d)
    if not all(k in ev for k in ("t_on", "t_off", "k_counts_per_g")):
        return None
    t_on, t_off, fs = ev["t_on"], ev["t_off"], ev["fs_hz"]
    y = (raw - ev["base_mean"]) / ev["k_counts_per_g"]          # g, 0 = empty cell

    m_on = (t >= t_on) & (t <= t_off - 1.0)                     # cut 1 s before removal
    m_off = t >= t_off
    t_place, info_on = phase(t[m_on], y[m_on], t_on, args, fs)
    t_rem, info_off = phase(t[m_off], y[m_off], t_off, args, fs)
    return dict(run=os.path.basename(d), mass_g=ev["mass_g"], hold_s=float(t_off - t_on),
                t_place=t_place, t_removal=t_rem,
                on=info_on, off=info_off, zero_offset_g=info_off["final"])


# ============================================================ Models time = f(mass, load duration)
# Regression columns (besides the constant) for each model
MODELS = {
    "constant": [],
    "log-mass": ["ln_m"],
    "mass": ["m"],
    "log-mass+duration": ["ln_m", "ln_d"],      # for the removal: load duration
}
ORDER = ["constant", "log-mass", "mass", "log-mass+duration"]   # from simplest to most complex


def feat_row(model, m, d):
    row = [1.0]
    for f in MODELS[model]:
        row.append({"ln_m": np.log(m), "m": m, "ln_d": np.log(max(d, 1e-3))}[f])
    return np.array(row)


def fit_model(model, ts, ms, ds):
    """Linear regression t = X·beta. None if not enough runs (n >= k + 2)."""
    X = np.array([feat_row(model, m, d) for m, d in zip(ms, ds)])
    y = np.asarray(ts, dtype=float)
    n, k = X.shape
    if n < k + 2 or np.linalg.matrix_rank(X) < k:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    s2 = float(resid @ resid / dof)
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)               # leverages
    press = float(np.sqrt(np.mean((resid / (1 - h)) ** 2)))  # leave-one-out error
    return dict(model=model, columns=["1"] + MODELS[model], beta=beta.tolist(),
                XtX_inv=XtXi.tolist(), s2=s2, dof=dof, n=n, rmse_loo_s=press,
                mass_min_g=float(min(ms)), mass_max_g=float(max(ms)),
                duration_min_s=float(min(ds)), duration_max_s=float(max(ds)))


def predict(fit, m, d, p=None):
    """Predicted mean value (p=None) or one-sided prediction bound at level p."""
    if fit.get("model") == "provisional":
        return fit["value_s"]
    x0 = feat_row(fit["model"], m, d)
    yhat = float(x0 @ np.array(fit["beta"]))
    if p is None:
        return yhat
    se = np.sqrt(fit["s2"] * (1 + x0 @ np.array(fit["XtX_inv"]) @ x0))
    return yhat + float(student_t.ppf(p, fit["dof"])) * se


def choose_model(ts, ms, ds, requested, with_duration):
    """Fit the possible models, keep the requested one or (auto) the one with the smallest
    leave-one-out error. Returns (selected model, all fitted models)."""
    names = [n for n in ORDER if with_duration or "duration" not in n]
    fits = {n: fit_model(n, ts, ms, ds) for n in names}
    fits = {n: f for n, f in fits.items() if f is not None}
    if not fits:
        return None, {}
    if requested != "auto":
        if requested in fits:
            return fits[requested], fits
        print(f"   !! model '{requested}' impossible with these runs -> automatic choice")
    best = min(fits.values(), key=lambda f: f["rmse_loo_s"])
    # within 10 %, prefer the simplest model
    for n in names:
        if n in fits and fits[n]["rmse_loo_s"] <= 1.1 * best["rmse_loo_s"]:
            return fits[n], fits
    return best, fits


def equation(fit):
    if fit.get("model") == "provisional":
        return f"t = {fit['value_s']:.2f} s (provisional)"
    names = {"1": "", "ln_m": "·ln(mass_g)", "m": "·mass_g", "ln_d": "·ln(load_duration_s)"}
    terms = [f"{b:+.3f}{names[c]}" for b, c in zip(fit["beta"], fit["columns"])]
    return "t = " + " ".join(terms) + " s"


# ============================================================ Reuse
def wait_times(level="99", mass=None, load_duration=None,
               path=os.path.join(RUNS_DIR, "stabilisation.json")):
    """Recommended wait times (prediction bound), for use by other programs:
         from stabilisation import wait_times
         t_place, t_removal = wait_times("99.9", mass=1500, load_duration=30)
    level: "95", "99", "99.9" or "99.99". mass in g, load_duration in s (time the load stayed
    on before removal). If the model doesn't depend on them, these arguments are ignored.
    Returns (wait after a placement in s, wait after a removal in s)."""
    import warnings
    with open(path, encoding="utf-8") as f:
        models = json.load(f)["models"]
    p = float(level) / 100
    out = []
    for key in ("after_placement", "after_removal"):
        fit = models.get(key)
        if fit is None:
            raise ValueError(f"No '{key}' model: run stabilisation.py first")
        cols = fit.get("columns", [])
        if ("ln_m" in cols or "m" in cols) and mass is None:
            raise ValueError(f"The '{key}' model depends on the mass: give mass=...")
        if "ln_d" in cols and load_duration is None:
            raise ValueError(f"The '{key}' model depends on the load duration: give load_duration=...")
        m = mass if mass is not None else 1.0
        d = load_duration if load_duration is not None else 1.0
        if fit.get("model") != "provisional":
            if mass is not None and not fit["mass_min_g"] <= mass <= fit["mass_max_g"]:
                warnings.warn(f"{key}: mass {mass} g outside the measured range "
                              f"[{fit['mass_min_g']:g}, {fit['mass_max_g']:g}] g (extrapolation)")
            if "ln_d" in cols and not fit["duration_min_s"] <= d <= fit["duration_max_s"]:
                warnings.warn(f"{key}: duration {d} s outside the measured range (extrapolation)")
        out.append(float(max(0.0, predict(fit, m, d, p))))
    return tuple(out)


# ============================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run folders (default: all runs/drift_*)")
    ap.add_argument("--criterion", choices=["band+slope", "band", "slope", "noise"],
                    default="band+slope")
    ap.add_argument("--band", type=float, nargs="+", default=[-0.5, 0.5], metavar="G",
                    help="band in g: 'MIN MAX' (e.g. -0.5 0.5) or one value for ±")
    ap.add_argument("--slope", default="auto",
                    help="max slope in g/s, or 'auto' (default) = 1.5 x 99.5th percentile of |slope| at the end of the phase")
    ap.add_argument("--window", type=float, default=2.0, help="sliding window (s)")
    ap.add_argument("--hold", type=float, default=10.0, help="min time the criterion must stay true (s)")
    ap.add_argument("--model", default="auto", choices=["auto"] + ORDER,
                    help="model time = f(mass); auto = smallest leave-one-out error")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    if args.slope != "auto":
        try:
            args.slope = float(args.slope)
        except ValueError:
            ap.error("--slope expects a number (g/s) or 'auto'")
    if len(args.band) == 1:
        args.band = [-abs(args.band[0]), abs(args.band[0])]
    elif len(args.band) != 2 or args.band[0] >= args.band[1]:
        ap.error("--band expects 'MIN MAX' with MIN < MAX, or a single value")

    dirs = args.runs or sorted(d for d in glob.glob(os.path.join(RUNS_DIR, "drift_*"))
                               if os.path.isdir(d))
    results = []
    for d in dirs:
        try:
            r = analyse_run(d, args)
        except (OSError, ValueError, KeyError) as e:
            print(f"  {os.path.basename(d)} skipped ({e})")
            continue
        if r is None:
            print(f"  {os.path.basename(d)} skipped (incomplete run)")
            continue
        results.append(r)
    if not results:
        print("No usable run. Run test_drift.py first.")
        return

    # ---- Reminder of the criterion
    lo, hi = args.band
    p_txt = "auto (1.5 x P99.5 of the stable slope)" if args.slope == "auto" else f"{args.slope:g} g/s"
    desc = {"band+slope": f"mean within [{lo:+g}, {hi:+g}] g AND |slope| < {p_txt}",
            "band": f"mean within [{lo:+g}, {hi:+g}] g",
            "slope": f"|slope| < {p_txt}",
            "noise": "mean within ±3σ/√n of the noise"}[args.criterion]
    print(f"\nCriterion: {desc}  (window {args.window:g} s, held {args.hold:g} s)")

    # Warning if an imposed slope threshold is too close to the slope noise
    if args.criterion in ("band+slope", "slope") and args.slope != "auto":
        sn = max(max(r["on"]["slope_noise"], r["off"]["slope_noise"]) for r in results)
        if args.slope < 3 * sn:
            print(f"!! Slope threshold {args.slope:g} g/s < 3 x slope noise ({sn:.3f} g/s): noise "
                  f"alone will often make the criterion fail. Increase --window or --slope.")

    # ---- 1) Time per run
    print("\n run                        | mass   | t_place  | t_removal | noise load/empty  | "
          "max slope load/empty  | zero after")
    for r in results:
        tp = f"{r['t_place']:.2f} s" if r["t_place"] is not None else "never"
        tr = f"{r['t_removal']:.2f} s" if r["t_removal"] is not None else "never"
        print(f" {r['run']:26s} | {r['mass_g']:5.0f}g | {tp:>8} | {tr:>9} | "
              f"{r['on']['noise']:.2f} / {r['off']['noise']:.2f} g     | "
              f"{r['on']['slope_max']:.3f} / {r['off']['slope_max']:.3f} g/s | {r['zero_offset_g']:+.2f} g")

    # ---- 2) Models time = f(mass [, load duration])
    print(f"\n=== Models over {len(results)} run(s) ===")
    fits, all_fits = {}, {}
    masses_tab = [250, 500, 1000, 1500, 2000, 2500]
    for key, name, label, with_duration in (("t_place", "after_placement", "After placement", False),
                                            ("t_removal", "after_removal", "After removal", True)):
        rows = [(r[key], r["mass_g"], r["hold_s"]) for r in results if r[key] is not None]
        print(f"\n{label} ({len(rows)} run(s), masses {sorted({int(m) for _, m, _ in rows})} g):")
        if not rows:
            print("   no value (criterion never reached: widen the band or the slope)")
            fits[name] = None
            continue
        ts, ms, ds = zip(*rows)
        fit, cand = choose_model(ts, ms, ds, args.model, with_duration)
        all_fits[name] = cand
        if fit is None:
            fit = dict(model="provisional", columns=["1"], value_s=1.2 * max(ts),
                       note="not enough runs: observed max + 20 %")
            print(f"   not enough runs for a model -> provisional: {fit['value_s']:.2f} s")
            fits[name] = fit
            continue
        fits[name] = fit
        for n, f in cand.items():
            mark = "  <- selected" if n == fit["model"] else ""
            print(f"   {n:17s} leave-one-out error = {f['rmse_loo_s']:6.2f} s{mark}")
        print(f"   {equation(fit)}   (residual σ {np.sqrt(fit['s2']):.2f} s, n = {fit['n']})")
        # Table of bounds
        durations = [10, 30, 120, 600] if "ln_d" in fit["columns"] else [np.median(ds)]
        for d in durations:
            if "ln_d" in fit["columns"]:
                outside = not fit["duration_min_s"] <= d <= fit["duration_max_s"]
                print(f"   load duration {d:g} s" + ("  (* outside measured range)" if outside else "") + ":")
            print("      mass (g)  | " + " | ".join(f"{100 * p:>6g} %" for p in LEVELS))
            for m in masses_tab:
                ext = "*" if not fit["mass_min_g"] <= m <= fit["mass_max_g"] else " "
                print(f"      {m:8d}{ext} | " +
                      " | ".join(f"{max(0, predict(fit, m, d, p)):6.2f} s" for p in LEVELS))
    print("\n* = outside the measured mass range (extrapolation, use with caution)")
    print("Student prediction bounds: a new run at this mass settles before this"
          "\nduration with the stated probability. More runs and different masses = tighter bounds.")
    n_never = sum(r[k] is None for r in results for k in ("t_place", "t_removal"))
    if n_never:
        print(f"({n_never} phase(s) where the criterion is never reached: excluded from the models)")

    # ---- CSV
    out_csv = os.path.join(RUNS_DIR, "stabilisation.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"criterion: {desc}", f"window={args.window}s", f"hold={args.hold}s"])
        w.writerow(["run", "mass_g", "load_duration_s", "t_place_s", "t_removal_s", "noise_g",
                    "zero_after_g"])
        for r in results:
            w.writerow([r["run"], r["mass_g"], f"{r['hold_s']:.1f}",
                        f"{r['t_place']:.3f}" if r["t_place"] is not None else "",
                        f"{r['t_removal']:.3f}" if r["t_removal"] is not None else "",
                        f"{r['on']['noise']:.3f}", f"{r['zero_offset_g']:.3f}"])
        w.writerow([])
        for name, fit in fits.items():
            if fit:
                w.writerow([name, fit["model"], equation(fit)])
    print(f"\nTable: {out_csv}")

    # ---- JSON for other programs
    out_json = os.path.join(RUNS_DIR, "stabilisation.json")
    doc = dict(
        version=2,
        generated_at=__import__("datetime").datetime.now().isoformat(timespec="seconds"),
        criterion=dict(type=args.criterion, band_g=list(args.band), slope_g_s=args.slope,
                       window_s=args.window, hold_s=args.hold, description=desc),
        usage="from stabilisation import wait_times ; "
              "t_place, t_removal = wait_times('99.9', mass=1500, load_duration=30)",
        models={name: (dict(fit, equation=equation(fit)) if fit else None)
                for name, fit in fits.items()},
        model_comparison={name: {n: f["rmse_loo_s"] for n, f in cand.items()}
                          for name, cand in all_fits.items()},
        runs=[dict(run=r["run"], mass_g=r["mass_g"], load_duration_s=r["hold_s"],
                   t_place_s=r["t_place"], t_removal_s=r["t_removal"],
                   noise_load_g=r["on"]["noise"], noise_empty_g=r["off"]["noise"],
                   zero_after_removal_g=r["zero_offset_g"])
              for r in results],
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"Data : {out_json}  (read back with wait_times(level, mass=..., load_duration=...))")

    if args.no_plot:
        return

    # ---- Plots
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for col, (key, ph, title) in enumerate((("t_place", "on", "After placement"),
                                            ("t_removal", "off", "After removal"))):
        ax_e, ax_s, ax_d = axes[0, col], axes[1, col], axes[2, col]
        for r in results:
            info = r[ph]
            line, = ax_e.plot(info["t"], info["err"], lw=0.8, label=r["run"])
            ax_s.plot(info["t"], info["slope"], lw=0.8, color=line.get_color())
            if r[key] is not None:
                ax_e.axvline(r[key], color=line.get_color(), ls="--", lw=0.8)
                ax_s.axvline(r[key], color=line.get_color(), ls="--", lw=0.8)
        if args.criterion != "noise":
            ax_e.axhspan(lo, hi, color="C2", alpha=0.15, label="band")
        ax_e.set_ylim(min(lo, -0.5) * 4, max(hi, 0.5) * 4)
        ax_e.set_xlim(0, 30)
        ax_e.set_title(f"{title}: sliding mean - final value")
        ax_e.set_ylabel("g")
        ax_e.grid(alpha=0.3)
        pm = max(r[ph]["slope_max"] for r in results)
        ax_s.axhspan(-pm, pm, color="C2", alpha=0.15)
        ax_s.set_ylim(-pm * 6, pm * 6)
        ax_s.set_xlim(0, 30)
        ax_s.set_title("Slope (regression over the window)")
        ax_s.set_ylabel("g/s")
        ax_s.set_xlabel("Time (s)")
        ax_s.grid(alpha=0.3)

        # Time as a function of mass + model + bounds
        name = "after_placement" if key == "t_place" else "after_removal"
        pts = [(r["mass_g"], r[key], r["hold_s"]) for r in results if r[key] is not None]
        if pts:
            pm_, pt_, pd_ = zip(*pts)
            sc = ax_d.scatter(pm_, pt_, c=np.log10(pd_), cmap="viridis", s=50, zorder=3)
            fit = fits.get(name)
            if fit and fit.get("model") != "provisional":
                mm = np.linspace(max(1.0, 0.8 * min(pm_)), 1.2 * max(max(pm_), 2500), 200)
                d_ref = float(np.median(pd_))
                ax_d.plot(mm, [predict(fit, m, d_ref) for m in mm], "k", lw=1.2, label="model")
                for p, c in zip(LEVELS, ("C0", "C1", "C3", "C4")):
                    ax_d.plot(mm, [max(0, predict(fit, m, d_ref, p)) for m in mm], "--", color=c,
                              lw=1, label=f"bound {100 * p:g} %")
                ax_d.axvspan(fit["mass_min_g"], fit["mass_max_g"], color="0.9", zorder=0)
                ax_d.legend(fontsize=7)
                extra = f" (load duration {d_ref:.0f} s)" if "ln_d" in fit["columns"] else ""
                ax_d.set_title(f"{fit['model']}{extra}", fontsize=9)
            if col == 1:
                fig.colorbar(sc, ax=ax_d, label="log10 load duration (s)")
        ax_d.set_xlabel("Mass (g)")
        ax_d.set_ylabel("Settling time (s)")
        ax_d.grid(alpha=0.3)
    axes[0, 1].legend(fontsize=7)
    fig.suptitle(f"Criterion: {desc}")
    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    out_png = os.path.join(RUNS_DIR, "stabilisation.png")
    fig.savefig(out_png, dpi=150)
    print(f"Plot : {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
