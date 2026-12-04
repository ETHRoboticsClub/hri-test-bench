"""
Load cell drift test: creep under load + return to zero after removal.

Procedure (everything is detected automatically, you only have to place / remove the mass):
  1. The script asks for the mass you are going to place.
  2. Baseline: empty cell for --baseline seconds (noise + zero).
  3. Place the mass whenever you want -> detected by the jump in value.
  4. Leave it as long as you want (e.g. 5-10 min). The terminal shows the drift
     every 15 s. When you remove it, press Enter (you can type a message
     first). Removal is detected automatically from the jump in value anyway.
  5. Return to zero: the script keeps measuring and stops by itself once the signal
     is back within tolerance AND no longer moving (or has settled with an offset).
     Enter during this phase = manual stop.

Results in  runs/drift_YYYYMMDD_HHMMSS/ :
  samples.csv   all samples (written live, nothing is lost if it crashes)
  resume.json   creep at 1/2/5/10 min, total creep, return time, noise...
  drift.png     full plot + creep zoom + return-to-zero zoom
And one line in runs/history_drift.csv.

Usage:
  python test_drift.py --port COM9
  options: --mass 2000 (otherwise asked)  --baseline 30  --tol-g 1.0  --max-recovery 1800
  Replay the analysis of a run: python test_drift.py --analyse runs/drift_20261202_140000
"""

import argparse
import csv
import json
import os
import queue
import threading
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
SUSTAIN = 20          # number of consecutive samples to validate a jump (0.25 s at 80 Hz)
STATUS_EVERY = 15.0   # s between two status prints


# ============================================================ Background serial reading
class Stream:
    def __init__(self, ser, csv_path):
        self.ser = ser
        self.t, self.raw = [], []
        self.lock = threading.Lock()
        self.last_wall = None
        self._last_us = None
        self._acc_us = 0
        self.f = open(csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t_s", "raw"])
        self.running = True
        self.ser.reset_input_buffer()
        self.ser.write(b"s\n")
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        """Warns if the Arduino stops sending data."""
        warned = False
        while self.running:
            time.sleep(1)
            with self.lock:
                last = self.last_wall
            if last is None:
                continue
            silent = time.time() - last
            if silent > 3 and not warned:
                print(f"\n!! No data for {silent:.0f} s: the Arduino is no longer responding "
                      "(loose contact? INT pin?). Ctrl+C to stop, the points are saved.")
                warned = True
            elif silent < 1 and warned:
                print("   (data received again)")
                warned = False

    def _run(self):
        while self.running:
            line = self.ser.readline().decode(errors="ignore").strip()
            if not line.startswith("D,"):
                if line.startswith("E,"):
                    print("\n[arduino] ERROR:", line[2:])
                elif line.startswith("I,"):
                    print("[arduino]", line[2:])
                continue
            p = line.split(",")
            try:
                us, r = int(p[1]), int(p[2])
            except (ValueError, IndexError):
                continue
            if self._last_us is None:
                self._last_us = us
            self._acc_us += (us - self._last_us) % (2**32)   # handles micros() overflow
            self._last_us = us
            ts = self._acc_us * 1e-6
            with self.lock:
                self.t.append(ts)
                self.raw.append(r)
                self.last_wall = time.time()
            self.w.writerow([f"{ts:.6f}", r])

    def get_from(self, i):
        with self.lock:
            return np.array(self.t[i:]), np.array(self.raw[i:], dtype=float)

    def count(self):
        with self.lock:
            return len(self.t)

    def now(self):
        with self.lock:
            return self.t[-1] if self.t else 0.0

    def wall_to_data(self, wall):
        with self.lock:
            if not self.t:
                return 0.0
            return self.t[-1] + (wall - self.last_wall)

    def close(self):
        self.running = False
        try:
            self.ser.write(b"x\n")
        except Exception:
            pass
        self.th.join(timeout=1)
        self.f.close()
        try:
            self.ser.close()
        except Exception:
            pass


# ============================================================ Keyboard input (non-blocking)
def start_input_thread(q):
    def run():
        while True:
            try:
                txt = input()
            except (EOFError, KeyboardInterrupt):
                return
            q.put((time.time(), txt.strip()))
    threading.Thread(target=run, daemon=True).start()


def wait_for(stream, pred, start_idx, tick=None):
    """Waits for SUSTAIN consecutive samples satisfying pred. Returns (index, t) of the first."""
    i, run, first = start_idx, 0, None
    while True:
        t, r = stream.get_from(i)
        for k in range(len(r)):
            if pred(r[k]):
                if run == 0:
                    first = (i + k, t[k])
                run += 1
                if run >= SUSTAIN:
                    return first
            else:
                run = 0
        i += len(r)
        if tick:
            tick()
        time.sleep(0.05)


def wait_data_time(stream, t_target):
    while stream.now() < t_target:
        time.sleep(0.05)


def mean_between(t, r, a, b):
    m = (t >= a) & (t <= b)
    return float(np.mean(r[m])) if m.any() else float("nan")


# ============================================================ Acquisition
def run_test(args):
    import serial

    mass = args.mass
    if mass is None:
        while True:
            s = input("Mass you are going to place (g): ").strip().replace(",", ".").rstrip("g")
            try:
                mass = float(s)
                break
            except ValueError:
                print("  -> a number in grams, e.g. 2000")
    tol_g = args.tol_g if args.tol_g else max(0.5, 0.0005 * mass)

    run_dir = os.path.join(RUNS_DIR, "drift_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    print("\nConnecting...")
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    time.sleep(2.5)                          # the Arduino restarts when the port is opened
    stream = Stream(ser, os.path.join(run_dir, "samples.csv"))
    events = dict(mass_g=mass, tol_g=tol_g, baseline_s=args.baseline, messages=[])
    msgs = queue.Queue()

    try:
        # ---- 1. Baseline
        print(f"\n1) EMPTY cell (support only). Baseline for {args.baseline:.0f} s, don't touch anything...")
        t_wait = time.time()
        while stream.count() < 20 and time.time() - t_wait < 8:
            stream.ser.write(b"s\n")             # restart streaming just in case
            time.sleep(0.5)
        if stream.count() < 20:
            raise RuntimeError(f"Only {stream.count()} samples received in 8 s: check the port, "
                               "the baud rate, and that the serial monitor is closed.")
        wait_data_time(stream, args.baseline)
        t, r = stream.get_from(0)
        base_mean, base_std = float(np.mean(r)), float(np.std(r))
        fs = (len(t) - 1) / (t[-1] - t[0])
        thr = max(20 * base_std, 1000.0)
        events.update(base_mean=base_mean, base_std=base_std, fs_hz=fs, t_base_end=float(t[-1]))
        print(f"   ok: {fs:.0f} Hz, zero = {base_mean:.0f}, noise = {base_std:.0f} counts")

        # ---- 2. Placement detection
        print(f"\n2) Place the {mass:g} g mass whenever you want (automatic detection)...")
        idx_start, t_start = wait_for(stream, lambda v: abs(v - base_mean) > thr, len(t))
        print("   Movement detected, waiting for the value to settle...")
        # Stable = 1 s of data with a standard deviation < 10x the baseline noise, and far from zero
        n1 = max(10, int(fs))
        while True:
            time.sleep(0.2)
            tt, rr = stream.get_from(max(idx_start, stream.count() - n1))
            if len(rr) < n1:
                continue
            if np.std(rr) < 10 * base_std and abs(np.mean(rr) - base_mean) > 10 * thr:
                break
            if tt[-1] - t_start > 30:
                print("   (still not stable after 30 s, continuing anyway)")
                break
        level = float(np.mean(rr))
        jump = level - base_mean
        k = jump / mass                           # counts/g (signed)
        idx_stable, t_stable = stream.count(), float(tt[-1])
        # t_on = instant where the signal crosses half of the jump
        t, r = stream.get_from(0)
        seg = np.arange(idx_start, len(r))
        cross = seg[np.abs(r[seg] - base_mean) > 0.5 * abs(jump)]
        t_on = float(t[cross[0]]) if len(cross) else float(t_start)
        idx_on = int(cross[0]) if len(cross) else idx_start
        events.update(t_on=t_on, t_stable=t_stable, jump_counts=jump, k_counts_per_g=k)
        print(f"   Load placed at t = {t_on:.1f} s, stable at t = {t_stable:.1f} s  "
              f"(jump = {jump:.0f} counts → {k:.2f} counts/g)")

        # ---- 3. Hold
        start_input_thread(msgs)
        print("\n3) Leave the mass in place. When you remove it: Enter (optional message).")
        print("   Drift shown in g relative to the value just after placement:")
        print(f"   I'll tell you when the creep has stabilised (slope < {tol_g / 5:.2f} g/min "
              f"over 60 s, after at least {args.min_hold:.0f} s).")
        last_status = [stream.now()]
        hold_ok = [False]

        def tick_hold():
            now = stream.now()
            while not msgs.empty():
                w, txt = msgs.get()
                events["messages"].append(dict(t=stream.wall_to_data(w), phase="removal", text=txt))
                print("   (message noted, waiting for the jump in value...)")
            if now - last_status[0] >= STATUS_EVERY:
                last_status[0] = now
                tt, rr = stream.get_from(max(0, stream.count() - int(60 * fs)))
                keep = tt >= t_on + 3
                tt, rr = tt[keep], rr[keep]
                if len(tt) < 10:
                    return
                cur = (np.mean(rr[tt >= now - 1]) - level) / k
                slope = np.polyfit(tt, rr, 1)[0] / k * 60                       # g/min
                print(f"   t+{now - t_on:6.0f} s  drift = {cur:+7.2f} g  ({100 * cur / mass:+.3f} %)"
                      f"  slope = {slope:+6.2f} g/min")
                if (not hold_ok[0] and now - t_on >= args.min_hold and now - tt[0] >= 59
                        and abs(slope) < tol_g / 5):
                    hold_ok[0] = True
                    events["t_hold_stable"] = float(now)
                    print("\a\n   >>> Creep stabilised: you can REMOVE THE MASS (then Enter). <<<\n")

        idx_off, t_off = wait_for(stream, lambda v: abs(v - base_mean) < 0.5 * abs(jump),
                                  idx_stable, tick=tick_hold)
        events["t_off"] = float(t_off)
        print(f"\n   Removal detected at t = {t_off:.1f} s (held for {t_off - t_on:.0f} s)")

        # ---- 4. Return to zero
        print(f"\n4) Return to zero: auto stop when |offset| < {tol_g:.2f} g and stable "
              f"(min {args.min_recovery:.0f} s). Enter = manual stop.")
        stable_since, reason = None, None
        last_check = t_off
        last_status[0] = t_off
        while reason is None:
            time.sleep(0.2)
            now = stream.now()
            while not msgs.empty():
                w, txt = msgs.get()
                td = stream.wall_to_data(w)
                if td - t_off < 15:               # removal Enter arriving just after the detection
                    events["messages"].append(dict(t=td, phase="removal", text=txt))
                else:
                    events["messages"].append(dict(t=td, phase="manual_stop", text=txt))
                    reason = "manual stop"
            if now - last_check < 1.0:
                continue
            last_check = now
            # Window of the last 60 s, without the removal jump
            tt, rr = stream.get_from(max(0, stream.count() - int(60 * fs)))
            keep = tt >= t_off + 2
            tt, rr = tt[keep], rr[keep]
            if len(tt) < 10:
                continue
            m10 = (np.mean(rr[tt >= now - 10]) - base_mean) / k
            slope = np.polyfit(tt, rr, 1)[0] / k * 60                           # g/min
            if now - last_status[0] >= STATUS_EVERY:
                last_status[0] = now
                print(f"   t_off+{now - t_off:5.0f} s  offset = {m10:+7.2f} g  slope = {slope:+6.2f} g/min")
            if now - t_off < args.min_recovery:
                continue
            # Stable = drift of less than tol_g in 5 min, measured over 60 s
            stable = abs(slope) < tol_g / 5 and now - tt[0] >= 59
            if stable:
                stable_since = stable_since or now
            else:
                stable_since = None
            if stable and abs(m10) < tol_g:
                reason = "back to normal"
            elif stable_since and now - stable_since >= 120:
                reason = "stabilised with an offset"
            elif now - t_off > args.max_recovery:
                reason = "max duration reached"
        events.update(t_end=float(stream.now()), stop_reason=reason)
        print(f"\n   End of measurement: {reason}")
    finally:
        stream.close()
        with open(os.path.join(run_dir, "events.json"), "w") as f:
            json.dump(events, f, indent=2)

    analyse(run_dir)


# ============================================================ Reusing the data
def load_run(run_dir):
    """Reload a run to reprocess it in another script:
         from test_drift import load_run
         t, raw, mass_g, ev = load_run("runs/drift_20261202_140000")
       t (s), raw (counts), mass_g (g, 0 = empty cell), ev = events (t_on, t_off, ...).
    """
    with open(os.path.join(run_dir, "events.json")) as f:
        ev = json.load(f)
    data = np.loadtxt(os.path.join(run_dir, "samples.csv"), delimiter=",", skiprows=1)
    t, raw = data[:, 0], data[:, 1]
    mass_g = (raw - ev["base_mean"]) / ev["k_counts_per_g"] if "k_counts_per_g" in ev else None
    return t, raw, mass_g, ev


# ============================================================ Analysis
def trailing_mean(y, n):
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.full_like(y, np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def analyse(run_dir, show=True):
    import matplotlib.pyplot as plt

    with open(os.path.join(run_dir, "events.json")) as f:
        ev = json.load(f)
    data = np.loadtxt(os.path.join(run_dir, "samples.csv"), delimiter=",", skiprows=1)
    t, r = data[:, 0], data[:, 1]
    mass, tol_g, fs = ev["mass_g"], ev["tol_g"], ev["fs_hz"]
    if "t_off" not in ev:
        print("Incomplete run (no removal detected): analysis impossible.")
        return
    t_on, t_off, k = ev["t_on"], ev["t_off"], ev["k_counts_per_g"]

    y = (r - ev["base_mean"]) / k                 # g, 0 = empty cell
    n1 = max(1, int(fs))
    y1 = trailing_mean(y, n1)                     # 1 s sliding mean (display)
    noise_g = ev["base_std"] / abs(k)

    # ---- Creep under load
    # Reference taken 5-7 s after placement: excludes the mass-placement transient
    ref = mean_between(t, y, t_on + 5, t_on + 7)
    hold = t_off - t_on
    creep_end = mean_between(t, y, t_off - 3.5, t_off - 0.5) - ref
    creep_at = {}
    for T in (30, 60, 120, 300, 600, 1200):
        if T + 1 < hold - 0.5:
            creep_at[f"{T}s"] = mean_between(t, y, t_on + T - 1, t_on + T + 1) - ref

    # ---- Return to zero
    n10 = max(1, int(10 * fs))
    post = t >= t_off + 1                         # exclude the removal jump
    y10 = np.full_like(y, np.nan)
    if post.sum() >= n10:
        y10[post] = trailing_mean(y[post], n10)
    t_return = None
    if post.any():
        tp, yp = t[post], y10[post]
        bad = ~(np.abs(yp) < tol_g)               # nan counts as "not back yet"
        if not bad[-1]:
            last_bad = np.where(bad)[0]
            j = last_bad[-1] + 1 if len(last_bad) else 0
            t_return = float(tp[j] - t_off)
    residual_end = float(np.nanmean(y[t >= t[-1] - 10]))

    res = dict(
        run=os.path.basename(run_dir), mass_g=mass, hold_s=hold,
        noise_g_single_sample=noise_g, k_counts_per_g=k,
        creep_end_g=creep_end, creep_end_pct=100 * creep_end / mass,
        creep_at_g=creep_at,
        return_time_s=t_return, tol_g=tol_g,
        residual_end_g=residual_end, recovery_duration_s=float(t[-1] - t_off),
        stop_reason=ev.get("stop_reason"),
        messages=ev.get("messages", []),
    )
    with open(os.path.join(run_dir, "resume.json"), "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== Results ===")
    print(f"Noise (1 sample)          : {noise_g:.2f} g")
    print(f"Hold                      : {hold:.0f} s at {mass:g} g")
    for kk, v in creep_at.items():
        print(f"Creep after {kk:>6}        : {v:+.2f} g ({100 * v / mass:+.3f} %)")
    print(f"Total creep               : {creep_end:+.2f} g ({100 * creep_end / mass:+.3f} %)")
    if t_return is not None:
        print(f"Back within ±{tol_g:.2f} g      : {t_return:.0f} s after removal")
        print(f"  -> recommended rest time between two measurements ≈ {1.2 * t_return:.0f} s")
    else:
        print(f"Not back within ±{tol_g:.2f} g (final offset {residual_end:+.2f} g)")

    # ---- History
    hist = os.path.join(RUNS_DIR, "history_drift.csv")
    new = not os.path.exists(hist)
    with open(hist, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "mass_g", "hold_s", "noise_g", "total_creep_g",
                        "creep_pct", "return_s", "tol_g", "final_offset_g", "stop"])
        w.writerow([res["run"], mass, f"{hold:.0f}", f"{noise_g:.3f}", f"{creep_end:.3f}",
                    f"{res['creep_end_pct']:.4f}", f"{t_return:.0f}" if t_return is not None else "",
                    f"{tol_g:.2f}", f"{residual_end:.3f}", res["stop_reason"]])

    # ---- Plots
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    ax = axes[0]
    ax.plot(t, y, color="0.8", lw=0.5, label="raw")
    ax.plot(t, y1, color="C0", lw=1.2, label="1 s mean")
    ax.axvline(t_on, color="C2", ls="--", label="placement")
    ax.axvline(t_off, color="C3", ls="--", label="removal")
    for msg in ev.get("messages", []):
        ax.axvline(msg["t"], color="C1", ls=":", lw=1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mass (g)")
    ax.set_title(f"Full run — {mass:g} g")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    mh = (t >= t_on + 5) & (t <= t_off - 0.5)
    ax.plot(t[mh] - t_on, y[mh] - ref, color="0.8", lw=0.5)
    ax.plot(t[mh] - t_on, y1[mh] - ref, color="C0", lw=1.2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Time since placement (s)")
    ax.set_ylabel("Creep (g)")
    ax.set_title(f"Creep under load: {creep_end:+.2f} g in {hold:.0f} s")
    sec = ax.secondary_yaxis("right", functions=(lambda g: 100 * g / mass, lambda p: p * mass / 100))
    sec.set_ylabel("% of the load")
    ax.grid(alpha=0.3)

    ax = axes[2]
    mp = post
    ax.plot(t[mp] - t_off, y[mp], color="0.8", lw=0.5, label="raw")
    ax.plot(t[mp] - t_off, y10[mp], color="C0", lw=1.2, label="10 s mean")
    ax.axhspan(-tol_g, tol_g, color="C2", alpha=0.15, label=f"tolerance ±{tol_g:.2f} g")
    if t_return is not None:
        ax.axvline(t_return, color="C2", ls="--", label=f"return: {t_return:.0f} s")
    ax.set_xlabel("Time since removal (s)")
    ax.set_ylabel("Offset from zero (g)")
    ax.set_title("Return to zero")
    lim = max(5 * tol_g, np.nanpercentile(np.abs(y10[mp]), 99) * 1.2) if mp.any() else 5 * tol_g
    ax.set_ylim(-lim, lim)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout(h_pad=3.0, w_pad=2.5)
    fig.savefig(os.path.join(run_dir, "drift.png"), dpi=150)
    print(f"\nResults in {run_dir}/ (drift.png, resume.json, samples.csv)")
    if show:
        plt.show()


# ============================================================ Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--mass", type=float, help="placed mass in g (otherwise asked)")
    ap.add_argument("--baseline", type=float, default=30.0, help="baseline duration (s)")
    ap.add_argument("--tol-g", type=float, help="return-to-zero tolerance (g), default max(0.5, 0.05 %% of the mass)")
    ap.add_argument("--min-hold", type=float, default=120.0,
                    help="min time under load before suggesting removal (s)")
    ap.add_argument("--min-recovery", type=float, default=60.0, help="min return-to-zero duration (s)")
    ap.add_argument("--max-recovery", type=float, default=1800.0, help="max return-to-zero duration (s)")
    ap.add_argument("--analyse", metavar="RUN_DIR", help="replay the analysis of a run")
    args = ap.parse_args()

    if args.analyse:
        analyse(args.analyse)
    else:
        if not args.port:
            ap.error("--port is required")
        run_test(args)


if __name__ == "__main__":
    main()
