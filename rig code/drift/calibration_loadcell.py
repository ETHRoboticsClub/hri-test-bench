"""
Multi-point calibration of the load cell (NAU7802) using the bench_acquisition firmware.

Each calibration creates a folder  runs/YYYYMMDD_HHMMSS/  containing:
  raw_samples.csv    all raw samples (to recompute everything later)
  points.csv         one summary per point (mean, standard deviation, drift...)
  calibration.json   the fitted models (degree 1, 2, 3) + the selected model
  calibration.png    the curves and residuals of each model
And adds a line to  runs/history.csv  to track the evolution over time.

Model: mass_g = f(x)  with  x = raw - raw_tare  (raw_tare = empty cell)
  f is a polynomial of degree 1 (line), 2 or 3. The models are compared with
  leave-one-out (LOO) cross-validation: the fit is redone without each point
  and the error on that point is measured. Unlike the plain residual, this does
  not artificially favour high degrees (overfitting).

Usage:
  pip install pyserial numpy matplotlib
  New calibration:
    python calibration_loadcell.py --port COM5
  Recompute an old run with another model (without measuring again):
    python calibration_loadcell.py --refit runs/20261126_183000 --deg 2

  Options: --baud 115200 (Uno) / 921600 (ESP32) / 1000000 (Mega)
           --fs 2500 (full scale in g) --settle 2 --avg 3 --deg 1|2|3
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
from numpy.polynomial import Polynomial

G = 9.80665            # m/s^2
ADC_MAX = 8_388_607    # 2^23 - 1 (24-bit signed ADC)
MAX_DEG = 3
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")


# ================================================================ Serial link
class Rig:
    def __init__(self, port, baud):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.2)
        time.sleep(2.5)                     # the board restarts when the port is opened
        self.info = self._read_info_lines()
        self.send("s")                      # start streaming
        time.sleep(0.3)

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())

    def _read_info_lines(self):
        info = []
        t_end = time.time() + 0.8
        while time.time() < t_end:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith(("I,", "E,")):
                print("  [arduino]", line[2:])
                info.append(line[2:])
        return info

    def acquire(self, duration):
        """Returns (t_s, raw) over `duration` seconds."""
        self.ser.reset_input_buffer()
        self.ser.readline()                 # discard a possibly truncated line
        t_us, raw = [], []
        t_end = time.time() + duration
        while time.time() < t_end:
            line = self.ser.readline().decode(errors="ignore").strip()
            if not line.startswith("D,"):
                if line.startswith("E,"):
                    print("  [arduino] ERROR:", line[2:])
                continue
            p = line.split(",")
            if len(p) < 3:
                continue
            try:
                t_us.append(int(p[1]))
                raw.append(int(p[2]))
            except ValueError:
                continue
        if len(raw) < 10:
            raise RuntimeError("No data received: check the port, the baud rate and the wiring.")
        t_us = np.array(t_us, dtype=np.int64)
        dt = np.diff(t_us) % (2**32)        # handles micros() overflow
        t_s = np.concatenate([[0], np.cumsum(dt)]) * 1e-6
        return t_s, np.array(raw, dtype=np.float64)

    def close(self):
        try:
            self.send("x")
        finally:
            self.ser.close()


# ================================================================ Acquisition
def measure_point(rig, idx, kind, mass_g, settle_s, avg_s, samples):
    print(f"  settling {settle_s:.1f} s ...", end="", flush=True)
    time.sleep(settle_s)
    print(f" measuring {avg_s:.1f} s ...", end="", flush=True)
    t_wall = time.time()
    t, raw = rig.acquire(avg_s)
    fs = (len(raw) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else float("nan")
    slope = np.polyfit(t, raw, 1)[0] if len(raw) > 2 else 0.0   # counts/s
    for ti, ri in zip(t, raw):
        samples.append((idx, kind, mass_g, round(t_wall + ti, 6), int(ri)))
    pt = dict(
        idx=idx, kind=kind, mass_g=mass_g,
        t_wall=t_wall + avg_s / 2,
        raw_mean=float(np.mean(raw)),
        raw_std=float(np.std(raw)),
        n=int(len(raw)),
        fs_hz=float(fs),
        drift_counts_per_s=float(slope),
        raw_max_abs=float(np.max(np.abs(raw))),
    )
    print(f" ok  (mean = {pt['raw_mean']:.0f}, std = {pt['raw_std']:.0f} counts, "
          f"{pt['fs_hz']:.0f} Hz, n = {pt['n']})")
    if pt["raw_max_abs"] > 0.95 * ADC_MAX:
        print("  !! WARNING: ADC close to saturation")
    if abs(slope) > 3 * pt["raw_std"] / max(avg_s, 1e-6):
        print("  !! The signal is still drifting during the measurement: increase --settle")
    return pt


def ask_mass(prompt):
    while True:
        s = input(prompt).strip().lower().replace(",", ".")
        if s in ("f", "fin", "q"):
            return None
        try:
            return float(s.rstrip("g"))
        except ValueError:
            print("  -> enter a mass in grams (e.g. 500) or 'f' to finish")


def run_acquisition(args):
    print("\n=== Load cell calibration ===")
    print("Tip: leave the setup powered for 10-15 min before starting.")
    print("Suggested masses: 0 → 500 → 1000 → 1500 → 2000 → 2500 then back down.\n")

    rig = Rig(args.port, args.baud)
    points, samples = [], []
    note = input("Note for this run (optional, e.g. '5 kg cell, after reassembly'): ").strip()
    try:
        t, raw = rig.acquire(1.0)
        fs = (len(raw) - 1) / (t[-1] - t[0])
        print(f"Stream OK: {fs:.0f} samples/s, raw noise = {np.std(raw):.0f} counts\n")

        input("1) EMPTY cell, then Enter...")
        points.append(measure_point(rig, 0, "zero_init", 0.0, args.settle, args.avg, samples))

        print("\n2) Place a mass, type its value in grams then Enter ('f' to finish).")
        while True:
            m = ask_mass("   Placed mass (g): ")
            if m is None:
                break
            if m > args.fs * 1.05:
                print(f"  -> above full scale ({args.fs:.0f} g), point rejected")
                continue
            points.append(measure_point(rig, len(points), "load", m,
                                        args.settle, args.avg, samples))

        input("\n3) Remove EVERYTHING from the cell, then Enter...")
        points.append(measure_point(rig, len(points), "zero_final", 0.0,
                                    args.settle, args.avg, samples))
    finally:
        rig.close()

    # ---- Save the raw data (before any analysis)
    run_dir = os.path.join(RUNS_DIR, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "raw_samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_idx", "kind", "mass_g", "t_unix_s", "raw"])
        w.writerows(samples)
    with open(os.path.join(run_dir, "points.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0].keys()))
        w.writeheader()
        w.writerows(points)
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(dict(note=note, port=args.port, baud=args.baud, full_scale_g=args.fs,
                       settle_s=args.settle, avg_s=args.avg, arduino_info=rig.info), f, indent=2)
    print(f"\nRaw data saved in {run_dir}/")
    return run_dir


# ================================================================ Analysis
def load_points(run_dir):
    with open(os.path.join(run_dir, "points.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "kind":
                r[k] = float(v)
    return rows


def fit_models(x, m, n_unique):
    models = {}
    for d in range(1, MAX_DEG + 1):
        if n_unique < d + 2:            # at least d+2 different masses to judge degree d
            break
        p = Polynomial.fit(x, m, d).convert()
        resid = p(x) - m
        loo = []
        for i in range(len(x)):
            mask = np.arange(len(x)) != i
            pi = Polynomial.fit(x[mask], m[mask], d)
            loo.append(pi(x[i]) - m[i])
        loo = np.array(loo)
        models[d] = dict(
            degree=d,
            coef=[float(c) for c in p.coef],          # m = c0 + c1*x + c2*x^2 + ...
            rmse_g=float(np.sqrt(np.mean(resid ** 2))),
            max_resid_g=float(np.max(np.abs(resid))),
            loo_rmse_g=float(np.sqrt(np.mean(loo ** 2))),
            resid_g=[float(r) for r in resid],
        )
    return models


def analyse(run_dir, fs_g=2500.0, deg=None, log_history=True):
    import matplotlib.pyplot as plt

    pts = load_points(run_dir)
    z0 = next(p for p in pts if p["kind"] == "zero_init")
    z1 = next(p for p in pts if p["kind"] == "zero_final")
    if sum(p["kind"] == "load" for p in pts) < 2:
        print("Not enough load points (min 2).")
        return

    # ---- Linear correction of the zero drift over time
    zero_drift = z1["raw_mean"] - z0["raw_mean"]
    dt_total = z1["t_wall"] - z0["t_wall"]
    for p in pts:
        frac = (p["t_wall"] - z0["t_wall"]) / dt_total if dt_total > 0 else 0.0
        p["x"] = p["raw_mean"] - zero_drift * frac - z0["raw_mean"]

    x = np.array([p["x"] for p in pts])
    m = np.array([p["mass_g"] for p in pts])
    n_unique = len(set(m))
    models = fit_models(x, m, n_unique)

    best = min(models.values(), key=lambda md: md["loo_rmse_g"])["degree"]
    if deg is None:
        # A higher degree is only taken if it improves the LOO by at least 20 %
        deg = 1
        for d in sorted(models):
            if d > deg and models[d]["loo_rmse_g"] < 0.8 * models[deg]["loo_rmse_g"]:
                deg = d
    if deg not in models:
        print(f"Degree {deg} impossible with {n_unique} different masses "
              f"(at least {deg + 2} needed). Using degree 1.")
        deg = 1
    sel = models[deg]
    sel_poly = Polynomial(sel["coef"])
    pred = sel_poly(x)

    sens_g_per_count = sel["coef"][1]                       # slope at zero
    noise_g = z0["raw_std"] * abs(sens_g_per_count)
    zero_drift_g = zero_drift * abs(sens_g_per_count)
    hyst = {}
    for mass in sorted(set(m)):
        vals = pred[m == mass]
        if len(vals) > 1:
            hyst[mass] = float(vals.max() - vals.min())
    hyst_max = max(hyst.values()) if hyst else None

    # ---- Report
    print("\n=== Model comparison ===")
    print(" deg | RMSE (g) | max resid (g) | LOO RMSE (g)")
    for d, md in models.items():
        tag = "  <- selected" if d == deg else ""
        tag += "  (best LOO)" if d == best else ""
        print(f"  {d}  | {md['rmse_g']:8.3f} | {md['max_resid_g']:13.3f} | {md['loo_rmse_g']:11.3f}{tag}")
    print(f"\nSelected model      : degree {deg}")
    print(f"Sensitivity (at 0)  : {1 / sens_g_per_count:.4f} counts/g")
    print(f"Max error           : {sel['max_resid_g']:.2f} g ({100 * sel['max_resid_g'] / fs_g:.3f} % FS)")
    print(f"Noise (1 sample)    : {noise_g:.2f} g  ({noise_g * G:.1f} mN)")
    print(f"Zero drift          : {zero_drift_g:+.2f} g over {dt_total:.0f} s (corrected)")
    if hyst_max is not None:
        print(f"Hysteresis/repeat.  : {hyst_max:.2f} g max")

    # ---- calibration.json
    calib = dict(
        run=os.path.basename(run_dir),
        model=dict(type="polynomial", degree=deg, coef_g=sel["coef"],
                   input="x = raw - raw_tare (raw_tare = mean of the empty cell, redo every session)",
                   output="mass_g = sum(coef_g[i] * x**i) ; force_N = mass_g / 1000 * 9.80665"),
        all_models={str(d): {k: v for k, v in md.items() if k != "resid_g"} for d, md in models.items()},
        sample_rate_hz=float(np.nanmean([p["fs_hz"] for p in pts])),
        counts_per_g_at_zero=float(1 / sens_g_per_count),
        noise_g_single_sample=float(noise_g),
        zero_drift_g=float(zero_drift_g),
        hysteresis_max_g=hyst_max,
        full_scale_g=fs_g,
    )
    with open(os.path.join(run_dir, "calibration.json"), "w") as f:
        json.dump(calib, f, indent=2)

    # ---- Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax1.scatter(m, x, c="k", zorder=3, label="measurements")
    xx = np.linspace(x.min(), x.max(), 200)
    for d, md in models.items():
        style = "-" if d == deg else "--"
        ax1.plot(Polynomial(md["coef"])(xx), xx, style, lw=1.2, label=f"degree {d}")
        ax2.plot(m, md["resid_g"], "o" + style, ms=4, lw=0.8, label=f"degree {d}")
    ax1.set_ylabel("x = raw - tare (counts)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Mass (g)")
    ax2.set_ylabel("Residual (g)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.suptitle(f"Calibration {os.path.basename(run_dir)} — selected model: degree {deg}")
    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    fig.savefig(os.path.join(run_dir, "calibration.png"), dpi=150)

    # ---- Global history
    if log_history:
        hist_path = os.path.join(RUNS_DIR, "history.csv")
        new = not os.path.exists(hist_path)
        note = ""
        meta_path = os.path.join(run_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                note = json.load(f).get("note", "")
        with open(hist_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run", "n_points", "selected_deg", "counts_per_g",
                            *[f"loo_rmse_deg{d}_g" for d in range(1, MAX_DEG + 1)],
                            "max_resid_g", "noise_g", "zero_drift_g", "hysteresis_g", "note"])
            w.writerow([os.path.basename(run_dir), len(pts), deg, f"{1 / sens_g_per_count:.4f}",
                        *[f"{models[d]['loo_rmse_g']:.3f}" if d in models else "" for d in range(1, MAX_DEG + 1)],
                        f"{sel['max_resid_g']:.3f}", f"{noise_g:.3f}", f"{zero_drift_g:.3f}",
                        f"{hyst_max:.3f}" if hyst_max is not None else "", note])

    print(f"\nResults in {run_dir}/ (calibration.json, calibration.png)")
    plt.show()


# ================================================================ Use elsewhere
def load_calibration(path):
    """Returns a function raw -> force in N. Usage in your other scripts:
         to_newton = load_calibration("runs/20261126_183000/calibration.json")
         force = to_newton(raw, raw_tare)
    """
    with open(path) as f:
        poly = Polynomial(json.load(f)["model"]["coef_g"])
    return lambda raw, raw_tare: poly(np.asarray(raw, dtype=float) - raw_tare) / 1000 * G


# ================================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200,
                    help="115200 (Uno), 921600 (ESP32), 1000000 (Mega)")
    ap.add_argument("--fs", type=float, default=2500.0, help="full scale (g)")
    ap.add_argument("--settle", type=float, default=2.0, help="settling per point (s)")
    ap.add_argument("--avg", type=float, default=3.0, help="averaging per point (s)")
    ap.add_argument("--deg", type=int, choices=[1, 2, 3], help="force the model degree")
    ap.add_argument("--refit", metavar="RUN_DIR", help="recompute an existing run")
    args = ap.parse_args()

    if args.refit:
        analyse(args.refit, args.fs, args.deg, log_history=False)
    else:
        if not args.port:
            ap.error("--port is required for a new calibration")
        run_dir = run_acquisition(args)
        analyse(run_dir, args.fs, args.deg)


if __name__ == "__main__":
    main()
