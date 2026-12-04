"""
Live force reading with uncertainty: GUI for the load cell bench.

Shows the force (N) and the mass (g) averaged over a sliding window, with the expanded
uncertainty U95 from the model made by fit_model.py, its split into random / epistemic /
systematic, a stability indicator, the maximum force and a live plot. Can record to CSV.

Usage:
  python force_gui.py                       # choose the port and the model in the window
  python force_gui.py --port COM9           # connect directly
  python force_gui.py --model models/latest.json
  python force_gui.py --demo                # simulated load cell, to try without the bench

Model file: models/latest.json from fit_model.py (force + uncertainty). A calibration.json
from calibration_loadcell.py also works, but without uncertainty.
Raw stream of every session: live_logs/live_YYYYMMDD_HHMMSS.csv
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import numpy as np
from numpy.polynomial import Polynomial

HERE = os.path.dirname(os.path.abspath(__file__))
G = 9.80665
PLOT_S = 30.0          # seconds shown on the plot
UPDATE_MS = 100


def import_stream(drift_dir):
    drift_dir = os.path.abspath(drift_dir)
    if drift_dir not in sys.path:
        sys.path.insert(0, drift_dir)
    import test_drift
    return test_drift.Stream


# ============================================================ Simulated load cell (--demo)
class FakeSerial:
    """Simulated bench: press keys in the GUI demo panel to put / remove a mass."""

    def __init__(self):
        self.i = 0
        self.load = 0.0
        self.target = 0.0
        self.rng = np.random.default_rng()

    def reset_input_buffer(self):
        pass

    def write(self, b):
        pass

    def close(self):
        pass

    def readline(self):
        time.sleep(1 / 80)
        t = self.i / 80
        self.i += 1
        self.load += (self.target - self.load) * 0.15
        v = -120000 + 395.18 * self.load + self.rng.normal(0, 90 + 0.1 * self.load)
        return f"D,{int(t * 1e6) % 2 ** 32},{int(v)},0,0,0,0,0\n".encode()


# ============================================================ Model loading
def load_any_model(path):
    """Returns (to_newton, uncertainty or None, description)."""
    with open(path) as f:
        doc = json.load(f)
    if "uncertainty_model" in doc:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from fit_model import load_model
        to_n, unc = load_model(path)
        desc = f"fit_model, degree {doc['model']['degree']}, {len(doc.get('runs', []))} run(s)"
        rng = doc["uncertainty_model"].get("mass_range_g")
        return to_n, unc, desc, rng
    if "model" in doc and "coef_g" in doc["model"]:
        poly = Polynomial(doc["model"]["coef_g"])
        to_n = lambda raw, tare: poly(np.asarray(raw, dtype=float) - tare) / 1000 * G
        return to_n, None, f"calibration (degree {doc['model'].get('degree', '?')}), no uncertainty", None
    raise ValueError("unknown model format")


# ============================================================ GUI
class App(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title("Load cell — force & uncertainty")
        self.geometry("1100x760")
        self.minsize(900, 650)
        self.stream = None
        self.fake = None
        self.to_newton = None
        self.uncertainty = None
        self.mass_range = None
        self.tare = None
        self.max_F = None
        self.rec_file = None
        self.rec_writer = None
        self.rec_last_idx = 0
        self.Stream = None
        self._build()
        default_model = args.model or os.path.join(HERE, "models", "latest.json")
        if os.path.exists(default_model):
            self.set_model(default_model)
        self.after(UPDATE_MS, self.update_loop)
        if args.demo:
            self.after(200, self.connect)
        elif args.port:
            self.port_var.set(args.port)
            self.after(200, self.connect)

    # ---------------------------------------------------------------- layout
    def _build(self):
        style = ttk.Style(self)
        style.configure("Big.TLabel", font=("Segoe UI", 44, "bold"))
        style.configure("Mid.TLabel", font=("Segoe UI", 20))
        style.configure("Small.TLabel", font=("Segoe UI", 10))
        style.configure("Comp.TLabel", font=("Consolas", 11))

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Port").pack(side="left")
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(top, textvariable=self.port_var, width=12, values=self.list_ports())
        self.port_box.pack(side="left", padx=4)
        ttk.Button(top, text="↻", width=3, command=lambda: self.port_box.configure(values=self.list_ports())).pack(side="left")
        ttk.Label(top, text="Baud").pack(side="left", padx=(10, 0))
        self.baud_var = tk.StringVar(value=str(self.args.baud))
        ttk.Entry(top, textvariable=self.baud_var, width=8).pack(side="left", padx=4)
        self.conn_btn = ttk.Button(top, text="Connect", command=self.toggle_connect)
        self.conn_btn.pack(side="left", padx=8)
        ttk.Button(top, text="Model…", command=self.choose_model).pack(side="left", padx=(20, 4))
        self.model_lbl = ttk.Label(top, text="no model: raw counts only", style="Small.TLabel")
        self.model_lbl.pack(side="left")
        self.status_lbl = ttk.Label(top, text="disconnected", style="Small.TLabel", foreground="gray")
        self.status_lbl.pack(side="right")

        main = ttk.Frame(self, padding=8)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left", fill="y", padx=(0, 10))

        self.force_lbl = ttk.Label(left, text="— N", style="Big.TLabel")
        self.force_lbl.pack(anchor="w")
        self.unc_lbl = ttk.Label(left, text="± — N (U95)", style="Mid.TLabel")
        self.unc_lbl.pack(anchor="w")
        self.mass_lbl = ttk.Label(left, text="— g  ± — g", style="Mid.TLabel")
        self.mass_lbl.pack(anchor="w", pady=(6, 0))
        self.stab_lbl = tk.Label(left, text="●  no data", font=("Segoe UI", 13, "bold"), fg="gray")
        self.stab_lbl.pack(anchor="w", pady=(8, 4))
        self.range_lbl = ttk.Label(left, text="", style="Small.TLabel", foreground="#b36b00")
        self.range_lbl.pack(anchor="w")

        box = ttk.LabelFrame(left, text="Uncertainty (1σ)", padding=8)
        box.pack(fill="x", pady=10)
        self.comp_lbl = ttk.Label(box, text="—", style="Comp.TLabel", justify="left")
        self.comp_lbl.pack(anchor="w")

        ctl = ttk.LabelFrame(left, text="Controls", padding=8)
        ctl.pack(fill="x")
        row = ttk.Frame(ctl)
        row.pack(fill="x")
        ttk.Label(row, text="Averaging window (s)").pack(side="left")
        self.win_var = tk.DoubleVar(value=self.args.window)
        ttk.Spinbox(row, from_=0.05, to=30, increment=0.25, textvariable=self.win_var, width=6).pack(side="left", padx=6)
        row = ttk.Frame(ctl)
        row.pack(fill="x", pady=6)
        ttk.Button(row, text="Tare (empty cell)", command=self.do_tare).pack(side="left")
        ttk.Button(row, text="Reset max", command=self.reset_max).pack(side="left", padx=6)
        self.rec_btn = ttk.Button(row, text="● Record", command=self.toggle_record)
        self.rec_btn.pack(side="left")
        self.zoom_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctl, text="Zoom plot on current value (see the ±2σ bands)",
                        variable=self.zoom_var).pack(anchor="w")
        self.max_lbl = ttk.Label(ctl, text="max: —", style="Mid.TLabel")
        self.max_lbl.pack(anchor="w", pady=(6, 0))
        self.tare_lbl = ttk.Label(ctl, text="tare: not done", style="Small.TLabel")
        self.tare_lbl.pack(anchor="w")

        if self.args.demo:
            demo = ttk.LabelFrame(left, text="Demo: put a mass", padding=8)
            demo.pack(fill="x", pady=10)
            for g_ in (0, 250, 500, 1000, 2000):
                ttk.Button(demo, text=f"{g_} g", width=7,
                           command=lambda v=g_: setattr(self.fake, "target", float(v))).pack(side="left", padx=2)

        # Plot
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Force (N)")
        self.ax.grid(alpha=0.3)
        self.l_raw, = self.ax.plot([], [], color="0.75", lw=0.6, label="samples")
        self.l_avg, = self.ax.plot([], [], color="C0", lw=1.8, label="sliding mean")
        self.band = None
        self.l_s_hi, = self.ax.plot([], [], color="C3", lw=0.9, ls="--", label="±2σ single sample")
        self.l_s_lo, = self.ax.plot([], [], color="C3", lw=0.9, ls="--")
        from matplotlib.patches import Patch
        self.ax.legend(handles=[self.l_raw, self.l_avg,
                                Patch(color="C0", alpha=0.3, label="±2σ of the mean (U95)"),
                                self.l_s_hi], loc="upper left", fontsize=8)
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    @staticmethod
    def list_ports():
        try:
            from serial.tools import list_ports
            return [p.device for p in list_ports.comports()]
        except Exception:
            return []

    # ---------------------------------------------------------------- model
    def choose_model(self):
        path = filedialog.askopenfilename(initialdir=os.path.join(HERE, "models"),
                                          filetypes=[("JSON", "*.json")])
        if path:
            self.set_model(path)

    def set_model(self, path):
        try:
            self.to_newton, self.uncertainty, desc, self.mass_range = load_any_model(path)
            self.model_lbl.configure(text=f"{os.path.basename(path)} — {desc}")
        except Exception as e:
            messagebox.showerror("Model", f"Could not load {path}:\n{e}")

    # ---------------------------------------------------------------- connection
    def toggle_connect(self):
        if self.stream:
            self.disconnect()
        else:
            self.connect()

    def connect(self):
        try:
            if self.Stream is None:
                self.Stream = import_stream(self.args.drift_dir)
            os.makedirs(os.path.join(HERE, "live_logs"), exist_ok=True)
            log = os.path.join(HERE, "live_logs", "live_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
            if self.args.demo:
                self.fake = FakeSerial()
                ser = self.fake
            else:
                import serial
                ser = serial.Serial(self.port_var.get(), int(self.baud_var.get()), timeout=0.2)
                self.status_lbl.configure(text="connecting (board restarts)...", foreground="gray")
                self.update()
                time.sleep(2.5)
            self.stream = self.Stream(ser, log)
            self.tare = None
            self.max_F = None
            self.conn_btn.configure(text="Disconnect")
            self.after(2000, self.auto_tare)
        except Exception as e:
            messagebox.showerror("Connection", str(e))
            self.stream = None

    def auto_tare(self):
        if self.stream and self.tare is None:
            if messagebox.askyesno("Tare", "Is the cell empty (support only)?\nTare now?"):
                self.do_tare()

    def disconnect(self):
        if self.rec_file:
            self.toggle_record()
        if self.stream:
            threading.Thread(target=self.stream.close, daemon=True).start()
        self.stream = None
        self.conn_btn.configure(text="Connect")
        self.status_lbl.configure(text="disconnected", foreground="gray")

    def on_close(self):
        self.disconnect()
        self.destroy()

    # ---------------------------------------------------------------- actions
    def last(self, seconds):
        n = self.stream.count()
        fs = self.fs()
        k = max(2, int(seconds * fs))
        return self.stream.get_from(max(0, n - k))

    def fs(self):
        n = self.stream.count()
        if n < 20:
            return 80.0
        t, _ = self.stream.get_from(n - 200 if n > 200 else 0)
        return (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 80.0

    def do_tare(self):
        if not self.stream or self.stream.count() < 20:
            return
        t, r = self.last(self.args.tare_s)
        self.tare = float(np.mean(r))
        self.max_F = None
        self.tare_lbl.configure(text=f"tare: {self.tare:.0f} counts (std {np.std(r):.0f}, "
                                     f"{len(r)} samples) at {datetime.now():%H:%M:%S}")

    def reset_max(self):
        self.max_F = None

    def toggle_record(self):
        if self.rec_file:
            self.rec_file.close()
            self.rec_file = None
            self.rec_btn.configure(text="● Record")
            return
        if not self.stream:
            return
        os.makedirs(os.path.join(HERE, "recordings"), exist_ok=True)
        path = os.path.join(HERE, "recordings", "rec_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
        self.rec_file = open(path, "w", newline="")
        self.rec_writer = csv.writer(self.rec_file)
        self.rec_writer.writerow(["t_s", "raw", "force_N", "mass_g", "mean_force_N", "U95_N", "window_s"])
        self.rec_last_idx = self.stream.count()
        self.rec_btn.configure(text="■ Stop recording")
        self.status_lbl.configure(text=f"recording to {os.path.basename(path)}")

    # ---------------------------------------------------------------- update loop
    def update_loop(self):
        try:
            self.refresh()
        finally:
            self.after(UPDATE_MS, self.update_loop)

    def refresh(self):
        if not self.stream or self.stream.count() < 5:
            return
        fs = self.fs()
        silent = time.time() - (self.stream.last_wall or time.time())
        if silent > 2:
            self.status_lbl.configure(text=f"!! no data for {silent:.0f} s", foreground="red")
        else:
            self.status_lbl.configure(text=f"{fs:.0f} Hz" + ("  ● REC" if self.rec_file else ""),
                                      foreground="red" if self.rec_file else "green")

        win = max(0.05, float(self.win_var.get() or 1.0))
        t, r = self.last(win)
        n_avg = len(r)
        raw_mean = float(np.mean(r))
        tp, rp = self.last(PLOT_S)

        if self.to_newton is None or self.tare is None:
            # No model or no tare: raw counts only
            self.force_lbl.configure(text=f"{raw_mean:,.0f}".replace(",", " "))
            self.unc_lbl.configure(text="counts (raw)" + ("" if self.tare is not None else " — do a tare"))
            if self.tare is not None:
                self.mass_lbl.configure(text=f"Δ = {raw_mean - self.tare:,.0f} counts".replace(",", " "))
            self.update_plot(tp, rp, None, None, "counts")
            return

        F = float(self.to_newton(raw_mean, self.tare))
        mass = F * 1000 / G
        self.force_lbl.configure(text=f"{F:8.4f} N")
        if self.uncertainty:
            u = self.uncertainty(F, n_avg=n_avg)
            U = u["U95"]
            U1 = self.uncertainty(F, n_avg=1)["U95"]          # 2σ of a single sample
            self.unc_lbl.configure(text=f"± {U:.4f} N  (U95, mean of {n_avg} samples)")
            self.mass_lbl.configure(text=f"{mass:9.2f} g   ± {U * 1000 / G:.2f} g")
            gpn = 1000 / G
            self.comp_lbl.configure(text=(
                f"random      {u['random'] * 1000:7.2f} mN   {u['random'] * gpn:6.2f} g\n"
                f"  noise     {u['random_noise'] * 1000:7.2f} mN\n"
                f"  placement {u['random_between'] * 1000:7.2f} mN\n"
                f"epistemic   {u['epistemic'] * 1000:7.2f} mN   {u['epistemic'] * gpn:6.2f} g\n"
                f"systematic  {u['systematic'] * 1000:7.2f} mN   {u['systematic'] * gpn:6.2f} g\n"
                f"  hysteresis{u['systematic_hysteresis'] * 1000:7.2f} mN\n"
                f"total (1σ)  {u['total'] * 1000:7.2f} mN   {u['total'] * gpn:6.2f} g"))
        else:
            U = U1 = None
            self.unc_lbl.configure(text="(no uncertainty model)")
            self.mass_lbl.configure(text=f"{mass:9.2f} g")

        # Extrapolation warning
        if self.mass_range and not (self.mass_range[0] * 0.9 <= abs(mass) <= self.mass_range[1] * 1.05) \
                and abs(mass) > 5:
            self.range_lbl.configure(text=f"outside the calibrated range "
                                          f"{self.mass_range[0]:.0f}–{self.mass_range[1]:.0f} g")
        else:
            self.range_lbl.configure(text="")

        # Stability: change over the window compared with the uncertainty
        if len(t) > 5:
            slope = np.polyfit(t, self.to_newton(r, self.tare), 1)[0]          # N/s
            change = abs(slope) * max(win, 0.5)
            ref = U if U else 0.01 * max(abs(F), 0.1)
            if change < ref:
                self.stab_lbl.configure(text="●  stable", fg="#1a9641")
            else:
                self.stab_lbl.configure(text=f"●  changing ({slope:+.3f} N/s)", fg="#e66101")

        # Max
        if self.max_F is None or abs(F) > abs(self.max_F):
            self.max_F = F
        self.max_lbl.configure(text=f"max: {self.max_F:.4f} N  ({self.max_F * 1000 / G:.1f} g)")

        # Recording
        if self.rec_file:
            tt, rr = self.stream.get_from(self.rec_last_idx)
            self.rec_last_idx += len(rr)
            Fs = self.to_newton(rr, self.tare)
            for ti, ri, fi in zip(tt, rr, np.atleast_1d(Fs)):
                self.rec_writer.writerow([f"{ti:.6f}", int(ri), f"{fi:.6f}", f"{fi * 1000 / G:.4f}",
                                          f"{F:.6f}", f"{U:.6f}" if U else "", win])

        self.update_plot(tp, self.to_newton(rp, self.tare), F, U, "N", win, fs, U1)

    def update_plot(self, t, y, F, U, unit, win=1.0, fs=80.0, U1=None):
        if len(t) < 2:
            return
        x = t - t[-1]
        y = np.asarray(y, dtype=float)
        self.l_raw.set_data(x, y)
        n = max(1, int(win * fs))
        if len(y) > n:
            c = np.cumsum(np.insert(y, 0, 0.0))
            avg = (c[n:] - c[:-n]) / n
            self.l_avg.set_data(x[n - 1:], avg)
        else:
            self.l_avg.set_data(x, y)
            avg = y
        if self.band is not None:
            self.band.remove()
            self.band = None
        xa = x[-len(avg):]
        if U:
            self.band = self.ax.fill_between(xa, avg - U, avg + U, color="C0", alpha=0.3, lw=0)
        if U1:
            self.l_s_hi.set_data(xa, avg + U1)
            self.l_s_lo.set_data(xa, avg - U1)
        else:
            self.l_s_hi.set_data([], [])
            self.l_s_lo.set_data([], [])
        self.ax.set_ylabel(f"Force ({unit})")
        self.ax.set_xlim(-PLOT_S, 0)
        if self.zoom_var.get() and F is not None and (U1 or U):
            half = 3 * max(U1 or 0, U or 0)
            self.ax.set_ylim(F - half, F + half)
        else:
            lo, hi = float(np.min(y)), float(np.max(y))
            pad = max(0.05 * (hi - lo), (U1 or U or 0) * 3, 1e-3 if unit == "N" else 50)
            self.ax.set_ylim(lo - pad, hi + pad)
        self.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--model", help="model JSON (default: models/latest.json)")
    ap.add_argument("--window", type=float, default=1.0, help="averaging window (s)")
    ap.add_argument("--tare-s", type=float, default=2.0, help="tare duration (s)")
    ap.add_argument("--drift-dir", default=os.path.join(HERE, "..", "drift"))
    ap.add_argument("--demo", action="store_true", help="simulated load cell")
    args = ap.parse_args()
    App(args).mainloop()


if __name__ == "__main__":
    main()
