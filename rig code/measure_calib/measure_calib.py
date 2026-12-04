"""
Dynamic load cell measurement: records ~1000 points per mass, using the settling times
measured in ../drift. Output = points only; the fit is done by another program.

Procedure:
  1. Initial zero: empty cell (support only).
  2. You type the mass in g.
  3. "PLACE the mass": placement is detected from the jump in value.
  4. The script waits for the settling time after placement (prediction bound at --level,
     default 95 %, for this mass, from ../drift/runs/stabilisation.json), then records
     --n-points samples (default 1000, ~12.5 s at 80 Hz).
  5. "REMOVE the mass": removal is detected, then the script waits for the return time
     (bound at --level, for this mass AND the actual load duration).
     While waiting, you can already type the next mass.
  6. Back to 2. Type 'f' instead of a mass to finish: a final zero is measured.
  No zero between masses by default (the load history is kept, e.g. for hysteresis:
  go up then down in mass). --tare-each adds a zero after each removal.

Results in  runs/calib_YYYYMMDD_HHMMSS/ :
  samples.csv   every sample, written live (nothing is lost if it crashes)
  points.csv    one line per point, in measurement order:
                  kind (zero/load), phase (initial/between/final), mass_g,
                  raw_mean, raw_std, n, n_eff (effective independent samples),
                  raw_sem (= std/sqrt(n_eff)), slope_counts_s, t_start, t_end,
                  for loads: t_on, t_off, load_duration_s, wait_place_s, wait_removal_s
  meta.json     settings, wait times used for each mass

Usage:
  python measure_calib.py --port COM9
  options: --level 95 (95, 99, 99.9, 99.99)  --n-points 1000  --tare-s 3  --tare-each
           --fs 2500  --drift-dir ../drift  --default-place 10 --default-removal 20

From the fit program:
  from measure_calib import load_points
  pts = load_points("runs/calib_20261202_180000")
"""

import argparse
import csv
import json
import os
import queue
import sys
import time
import warnings
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
G = 9.80665
ADC_MAX = 8_388_607


def import_drift(drift_dir):
    """Imports the serial tools and wait_times from the drift folder."""
    drift_dir = os.path.abspath(drift_dir)
    if drift_dir not in sys.path:
        sys.path.insert(0, drift_dir)
    import test_drift
    import stabilisation
    return test_drift, stabilisation, drift_dir


# ============================================================ Small helpers
def n_effective(x):
    """Effective number of independent samples (lag-1 autocorrelation, AR(1) model).
    Neighbouring samples are correlated, so std/sqrt(n) would be too optimistic."""
    n = len(x)
    if n < 10:
        return float(n)
    d = x - x.mean()
    rho = float(np.dot(d[:-1], d[1:]) / np.dot(d, d)) if np.dot(d, d) > 0 else 0.0
    rho = min(max(rho, 0.0), 0.99)
    return float(n * (1 - rho) / (1 + rho))


def stats_block(t, r):
    slope = float(np.polyfit(t, r, 1)[0]) if len(r) > 2 else 0.0
    neff = n_effective(r)
    std = float(np.std(r, ddof=1))
    return dict(raw_mean=float(np.mean(r)), raw_std=std, n=int(len(r)), n_eff=neff,
                raw_sem=std / np.sqrt(neff), slope_counts_s=slope,
                t_start=float(t[0]), t_end=float(t[-1]),
                raw_max_abs=float(np.max(np.abs(r))))


def parse_mass(txt):
    s = txt.strip().lower().replace(",", ".").rstrip("g").strip()
    if s in ("f", "fin", "q", "quit", "finish"):
        return "f"
    try:
        v = float(s)
        return v if v > 0 else None
    except ValueError:
        return None


class Inputs:
    """Keyboard lines typed at any time are queued; masses typed in advance are kept."""

    def __init__(self, td):
        self.q = queue.Queue()
        td.start_input_thread(self.q)
        self.pending = []

    def poll(self):
        while not self.q.empty():
            _, txt = self.q.get()
            v = parse_mass(txt)
            if v is None:
                if txt:
                    print(f"   (ignored '{txt}': type a mass in g or 'f')")
                continue
            self.pending.append(v)
            print(f"   -> next: {'finish' if v == 'f' else f'{v:g} g'} (noted)")

    def wait_enter(self, prompt):
        """Waits for Enter (uses the same keyboard thread, so no conflict with input())."""
        print(prompt, end="", flush=True)
        self.q.get()

    def next_mass(self, prompt):
        self.poll()
        if self.pending:
            return self.pending.pop(0)
        print(prompt, end="", flush=True)
        while True:
            _, txt = self.q.get()
            v = parse_mass(txt)
            if v is not None:
                return v
            print("   -> a mass in grams (e.g. 500) or 'f' to finish: ", end="", flush=True)


# ============================================================ Acquisition
def run_measure(args):
    import serial
    td, stab, drift_dir = import_drift(args.drift_dir)
    stab_json = os.path.join(drift_dir, "runs", "stabilisation.json")
    have_stab = os.path.exists(stab_json)

    def get_waits(mass, load_duration=None):
        if not have_stab:
            return args.default_place, args.default_removal
        try:
            with warnings.catch_warnings():
                if load_duration is None:          # placement only: silence duration warnings
                    warnings.simplefilter("ignore")
                return stab.wait_times(args.level, mass=mass,
                                       load_duration=load_duration if load_duration else 60.0,
                                       path=stab_json)
        except (ValueError, KeyError, OSError) as e:
            print(f"   !! wait_times failed ({e}) -> defaults")
            return args.default_place, args.default_removal

    run_dir = os.path.join(RUNS_DIR, "calib_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"\n=== Dynamic calibration — level {args.level} % ===")
    if have_stab:
        print(f"Wait times from {stab_json}")
    else:
        print(f"!! {stab_json} not found: fixed waits {args.default_place:g} s / "
              f"{args.default_removal:g} s (run stabilisation.py in the drift folder)")
    print("Tip: leave the setup powered 10-15 min before starting. Support stays on the cell.")

    note = input("Note for this run (optional): ").strip()
    print("\nConnecting...")
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    time.sleep(2.5)
    stream = td.Stream(ser, os.path.join(run_dir, "samples.csv"))
    inputs = Inputs(td)
    points, waits_used = [], []

    def record(n_needed, start_idx, abort_pred=None, label=""):
        """Waits for n_needed samples from start_idx. Returns (t, r) or None if aborted."""
        last_print = 0
        while True:
            t, r = stream.get_from(start_idx)
            if abort_pred is not None and len(r) and np.any(abort_pred(r)):
                return None
            if len(r) >= n_needed:
                return t[:n_needed], r[:n_needed]
            if label and time.time() - last_print > 2:
                last_print = time.time()
                print(f"\r   {label} {len(r):4d}/{n_needed}", end="", flush=True)
            inputs.poll()
            time.sleep(0.05)

    def tare(kind, phase=""):
        n = max(20, int(args.tare_s * fs))
        t, r = record(n, stream.count())
        p = dict(kind=kind, phase=phase, mass_g=0.0, **stats_block(t, r))
        points.append(p)
        print(f"   zero = {p['raw_mean']:.0f} counts (std {p['raw_std']:.0f}, n = {p['n']})")
        return p

    try:
        # ---- Wait for data
        t0 = time.time()
        while stream.count() < 20 and time.time() - t0 < 8:
            stream.ser.write(b"s\n")
            time.sleep(0.5)
        if stream.count() < 20:
            raise RuntimeError("No data: check the port, the baud rate, and close the serial monitor.")
        time.sleep(1.0)
        t, r = stream.get_from(0)
        fs = (len(t) - 1) / (t[-1] - t[0])
        print(f"Stream OK: {fs:.0f} Hz")

        # ---- 1. Initial tare
        inputs.wait_enter("\n1) EMPTY cell (support only), don't touch anything, then Enter...")
        z = tare("zero", "initial")
        base_std = z["raw_std"]
        thr = max(20 * base_std, 1000.0)
        k_est = None                                   # counts/g, learnt from the first load

        def zero_ref():
            return [p for p in points if p["kind"] == "zero"][-1]["raw_mean"]

        # ---- 2. Loop over masses
        while True:
            mass = inputs.next_mass("\n2) Mass to place (g), or 'f' to finish: ")
            if mass == "f":
                break
            if mass > args.fs * 1.05:
                print(f"   -> above full scale ({args.fs:.0f} g), ignored")
                continue
            t_place, _ = get_waits(mass)
            zero = zero_ref()                          # last zero measured
            print(f"\n   >>> PLACE the {mass:g} g mass now (wait after placement: {t_place:.1f} s)\a")

            # Placement detection
            idx_start, t_start = td.wait_for(stream, lambda v: abs(v - zero) > thr,
                                             stream.count(), tick=inputs.poll)
            # Settled enough to know the level (0.5 s with low spread), max 30 s
            n_half = max(10, int(0.5 * fs))
            while True:
                time.sleep(0.1)
                tt, rr = stream.get_from(max(idx_start, stream.count() - n_half))
                if len(rr) >= n_half and np.std(rr) < 10 * base_std:
                    break
                if stream.now() - t_start > 30:
                    print("   (not settled after 30 s, continuing anyway)")
                    break
            level = float(np.mean(rr))
            jump = level - zero
            t_all, r_all = stream.get_from(idx_start)
            cross = np.flatnonzero(np.abs(r_all - zero) > 0.5 * abs(jump))
            t_on = float(t_all[cross[0]]) if len(cross) else float(t_start)
            if k_est is None:
                k_est = jump / mass
            print(f"   placed at t = {t_on:.1f} s, waiting until t = {t_on + t_place:.1f} s...")
            td.wait_data_time(stream, t_on + t_place)

            # Recording
            start = stream.count()
            removed = lambda r, z0=zero, j=jump: np.abs(r - z0) < 0.5 * abs(j)
            got = record(args.n_points, start, abort_pred=removed, label="recording")
            print()
            if got is None:
                print("   !! the mass was removed during the recording: point discarded, "
                      "do it again after the return wait")
                ok_point = False
            else:
                ok_point = True
                t, r = got
                p = dict(kind="load", mass_g=mass, t_on=t_on, wait_place_s=t_place, **stats_block(t, r))
                if p["raw_max_abs"] > 0.95 * ADC_MAX:
                    print("   !! ADC close to saturation")
                drift_g = p["slope_counts_s"] * (p["t_end"] - p["t_start"]) / k_est
                print(f"   mean = {p['raw_mean']:.0f} counts, std = {p['raw_std'] / abs(k_est):.2f} g, "
                      f"n_eff = {p['n_eff']:.0f}, drift during recording = {drift_g:+.2f} g")

            # Removal
            print(f"\n   >>> REMOVE the mass\a")
            idx_off, t_off = td.wait_for(stream, lambda v: abs(v - zero) < 0.5 * abs(jump),
                                         start, tick=inputs.poll)
            load_duration = t_off - t_on
            _, t_removal = get_waits(mass, load_duration)
            if ok_point:
                p.update(t_off=t_off, load_duration_s=load_duration, wait_removal_s=t_removal)
                points.append(p)
            waits_used.append(dict(mass_g=mass, place_s=t_place, removal_s=t_removal,
                                   load_duration_s=load_duration, kept=ok_point))
            print(f"   removed after {load_duration:.1f} s under load. Return wait: {t_removal:.1f} s "
                  "(you can type the next mass now)")
            while stream.now() < t_off + t_removal:
                inputs.poll()
                left = t_off + t_removal - stream.now()
                print(f"\r   waiting {left:5.1f} s ", end="", flush=True)
                time.sleep(0.2)
            print()

            # Optional tare between masses (off by default: keeps the load history for hysteresis)
            if args.tare_each:
                print("   tare...")
                tare("zero", "between")
            if not ok_point:
                inputs.pending.insert(0, mass)          # same mass again

        # ---- 3. Final zero (the cell is empty after the last return wait)
        print("\n3) Final zero, don't touch anything...")
        tare("zero", "final")
    except KeyboardInterrupt:
        print("\nInterrupted: saving what was measured.")
    finally:
        stream.close()
        save_run(run_dir, points, dict(
            note=note, port=args.port, baud=args.baud, level=args.level, n_points=args.n_points,
            tare_s=args.tare_s, full_scale_g=args.fs, stabilisation_json=stab_json if have_stab else None,
            waits=waits_used))
    return run_dir


def save_run(run_dir, points, meta):
    if points:
        keys = []
        for p in points:
            keys += [k for k in p if k not in keys]
        with open(os.path.join(run_dir, "points.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(points)
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nData saved in {run_dir}/")


# ============================================================ Reading the points (for the fit program)
def load_points(run_dir):
    """Returns the list of points of a run (dicts, numbers as float):
         from measure_calib import load_points
         pts = load_points("runs/calib_20261202_180000")
         loads = [p for p in pts if p["kind"] == "load"]
       For each load: x = raw_mean - zero_interp is the tare-corrected value in counts."""
    with open(os.path.join(run_dir, "points.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("kind", "phase"):
                r[k] = float(v) if v not in ("", None) else float("nan")
    return rows


# ============================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--level", default="95", choices=["95", "99", "99.9", "99.99"],
                    help="level of the wait-time prediction bounds")
    ap.add_argument("--n-points", type=int, default=1000, help="samples recorded per mass")
    ap.add_argument("--tare-s", type=float, default=3.0, help="duration of each zero measurement (s)")
    ap.add_argument("--tare-each", action="store_true",
                    help="also measure a zero after each removal (off by default: keeps hysteresis)")
    ap.add_argument("--fs", type=float, default=2500.0, help="full scale (g)")
    ap.add_argument("--drift-dir", default=os.path.join(HERE, "..", "drift"))
    ap.add_argument("--default-place", type=float, default=10.0,
                    help="wait after placement if stabilisation.json is missing (s)")
    ap.add_argument("--default-removal", type=float, default=20.0,
                    help="wait after removal if stabilisation.json is missing (s)")
    args = ap.parse_args()

    if not args.port:
        ap.error("--port is required")
    run_measure(args)


if __name__ == "__main__":
    main()
