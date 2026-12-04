# ETHRC – Finger test bench: force measurement with uncertainty

A load cell (TAL220B + NAU7802 ADC) read by an Arduino, with the tools to characterise it, calibrate it, and use it to measure force with a quantified uncertainty. The Feetech HLS3606M servo reading is already in the firmware but only works on a board with a second hardware UART (Mega, ESP32).

The work is organised as a pipeline. Each step produces the data the next one needs:

```
 bench_acquisition.ino        drift/                    measure_calib/                 measure_calib/
 (firmware, streams    -->    test_drift.py      -->    measure_calib.py      -->      fit_model.py     -->   force_gui.py
  raw ADC over USB)           stabilisation.py          (record points per mass,       (model + uncertainty    (live force + U95)
                              (how long to wait         waiting only as long as         budget)
                               after place/remove)      needed)
```

## Folder layout

| Path | Content |
|---|---|
| `bench_acquisition/bench_acquisition.ino` | Arduino firmware: NAU7802 at 80 SPS (+ servo on Mega/ESP32), timestamped CSV over USB |
| `arudino_code_load_cell_only/` | Older, simpler version of the firmware (load cell only, no INT-pin fallback) |
| `drift/` | Drift and settling-time characterisation. **Has its own [README](drift/README.md)** with hardware wiring, firmware details and troubleshooting |
| `measure_calib/` | Calibration measurement, model fitting with uncertainty budget, live GUI, next-measurement suggestions. **Has its own [README](measure_calib/README.md)** |
| `rig print 1/`, `rig schema 1.png` | CAD / STL files and schematic of the mechanical rig |
| `meeting 06.11.pptx` | Meeting slides |

## Quick start

Python 3.10+ and the Arduino library **SparkFun Qwiic Scale NAU7802** are needed:

```
python -m pip install pyserial numpy matplotlib scipy
```

1. Upload `bench_acquisition/bench_acquisition.ino` (wiring in `drift/README.md`).
2. **Close the Arduino serial monitor** before running any Python script, otherwise the port is busy.
3. Let the bench warm up for 10–15 min. Keep the support on the cell during every zero.
4. Follow the four steps below. Replace `COM9` with your port.

### 1. Drift and settling times (`drift/`)

```
cd drift
python test_drift.py --port COM9        # one run per mass: place, hold, remove (repeat with several masses)
python clean_runs.py                    # dry run; add --apply to trash failed runs
python stabilisation.py --band 0.5      # settling times + Student prediction bounds
```

Produces `drift/runs/stabilisation.json`, which gives the recommended waiting time after placing and after removing a mass, at 95 / 99 / 99.9 / 99.99 % confidence. More runs at different masses and hold durations give tighter bounds.

### 2. Record the calibration points (`measure_calib/`)

```
cd measure_calib
python measure_calib.py --port COM9
```

1. Measures an initial zero (empty cell, support only).
2. Type a mass in g, then follow the prompts: **PLACE** → the script waits the settling time for that mass, then records 1000 samples → **REMOVE** → it waits the return time (you can already type the next mass).
3. Repeat for several masses, going up then down to see hysteresis. Type `f` to finish; a final zero is measured.
4. If you remove the mass during a recording, the point is discarded and the same mass is asked again.

Options: `--level 95|99|99.9|99.99` (confidence of the waiting times), `--n-points 1000`, `--tare-s 3`, `--tare-each` (zero after every mass), `--fs 2500` (full scale, g), `--default-place`, `--default-removal` (used if no `stabilisation.json` is found).

Ctrl+C once saves what was measured. The raw samples are written live to `runs/calib_*/samples.csv`.

### 3. Fit the model (`measure_calib/`)

```
python fit_model.py                              # all runs/calib_*
python fit_model.py runs/calib_A runs/calib_B    # selected runs
python fit_model.py --deg 2 --mass-tol 0.01%     # force the degree, reference masses known to 0.01 %
python fit_model.py --mass-tol 0.05              # reference masses known to ±0.05 g
```

Fits `mass_g = f(x)` with `x = raw − zero(t)` (the zero is interpolated in time between the zeros of the run), polynomial of degree 1–3, weighted least squares. A higher degree is kept only if its leave-one-out error is at least 20 % better. Results go to `models/model_YYYYMMDD_HHMMSS/` (`model.json`, `budget.csv`, `model.png`) and `models/latest.json`.

**Uncertainty budget** (1σ, in g; reported as U = 2u ≈ 95 %):

| Type | Components |
|---|---|
| Random | single-sample noise (÷ √n_eff), spread between repeated placements of the same mass |
| Epistemic | uncertainty of the fitted curve, difference to the next polynomial degree |
| Systematic | hysteresis, zero drift not removed by the interpolation, spread between sessions, tolerance of the reference masses |

### 4. Where to measure next (`measure_calib/`, optional)

```
python suggest_next.py                                       # uses runs/calib_*
python suggest_next.py --masses 250,500,1000,1500,2000,2500  # the weights you have
```
Proposes the next masses (greedy I-optimal design, gain per minute of bench time) and checks the protocol: descending points, replicates, number of runs and zeros. It only reduces the curve-fit term; hysteresis, zero drift and session spread depend on the protocol.

`plot_points.py` plots the recorded points of a run, and `drift/plot_mass_summary.py` plots mean creep and settling times per mass.

### 5. Live reading (`measure_calib/`)

```
python force_gui.py --port COM9
python force_gui.py --demo               # simulated load cell, no bench needed
```

Shows force (N) and mass (g) averaged over a sliding window (`--window`, default 1 s), the U95 with its random / epistemic / systematic split, a stability indicator, the maximum force and a 30 s plot, and can record to CSV. It uses `models/latest.json` by default. Tare with the cell empty before measuring: the model is applied to `raw − raw_tare`.

## Using the results in your own code

```python
# Force and uncertainty
from fit_model import load_model                      # from measure_calib/
to_newton, uncertainty = load_model("models/latest.json")
F = to_newton(raw, raw_tare)                          # N
u = uncertainty(F, n_avg=100)                         # components in N: u["total"], u["U95"]

# Waiting times
from stabilisation import wait_times                  # from drift/
t_place, t_removal = wait_times("95", mass=1500, load_duration=30)

# Raw data
from test_drift import load_run                       # from drift/
t, raw, mass_g, events = load_run("runs/drift_20261202_142627")
from measure_calib import load_points                 # from measure_calib/
pts = load_points("runs/calib_20261202_175152")
```

## Current state and caveats

- The only fitted model so far (`models/latest.json`) comes from **one calibration run** and is a **cubic**. With one run, the "sessions" systematic term cannot be estimated, so the budget is incomplete. Record several runs on different days and refit.
- Drift tests: noise is about 0.2 g per sample on the empty cell and 0.3–0.8 g under load. Creep over 2 min is small (a few tenths of a gram to ~1.5 g), but an earlier 11 min test at 1091 g (its folder is no longer in `drift/runs/`, its line is still in `history_drift.csv`) showed +16.9 g, so creep grows with hold time and should be checked for long holds.
- The 2111 g drift run (−242 g) is almost certainly a mechanical disturbance, not creep, and distorts the settling models (its auto slope threshold is huge). `clean_runs.py` does not flag it because the files are structurally valid: leave it out by passing the other runs explicitly to `stabilisation.py`.
- The mass range tested for settling times is limited (341–2111 g); `wait_times` warns when you extrapolate.
- The zero shifts by a few tenths of a gram after each load/unload. **Tare before every measurement.**

## Troubleshooting (short)

| Symptom | Likely cause |
|---|---|
| `could not open port 'COMx'` | Serial monitor or another script is using the port |
| Script stops printing, nothing happens | Someone clicked in the PowerShell window (QuickEdit pauses the program): press Esc. Otherwise check the mass is really removed and the USB cable |
| `No data for X s` | Loose contact (often when placing the mass), PC went to sleep |
| `E,NAU7802 not found` | SDA/SCL swapped, no 3.3 V, headers not soldered (I2C address 0x2A) |
| Warning "outside the measured range" | The mass is outside the masses used in the drift tests: add runs near it |

More details (wiring table, firmware commands, data layout of the drift runs): [drift/README.md](drift/README.md).
