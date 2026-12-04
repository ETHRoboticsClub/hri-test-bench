# measure_calib – calibration, uncertainty model and live force reading

Programs that turn the raw ADC stream of the load cell into a force with a quantified uncertainty:

| File | What it does |
|---|---|
| `measure_calib.py` | Records ~1000 samples per reference mass, waiting only as long as the settling times require. Output = points only |
| `fit_model.py` | Fits a calibration polynomial and builds the uncertainty budget (random, epistemic, systematic) |
| `force_gui.py` | Live force (N) and mass (g) with U95, stability indicator and CSV recording |
| `plot_points.py` | Plots the recorded points of a run: raw signal with the recorded windows, and `raw_mean` vs mass with error bars |
| `suggest_next.py` | Proposes which masses to measure next (I-optimal sequential design) and checks the protocol coverage |

They depend on the `../drift` folder: the serial reading code (`test_drift.py`) and the settling times (`../drift/runs/stabilisation.json`, from `stabilisation.py`). Run the drift tests first (see `../drift/README.md`), otherwise the scripts fall back to fixed default waits.

## Requirements

- The bench firmware `../bench_acquisition/bench_acquisition.ino` uploaded (wiring in `../drift/README.md`)
- Python 3.10+ : `python -m pip install pyserial numpy matplotlib scipy` (`force_gui.py` also uses tkinter, included with the standard Python installer)
- **Close the Arduino serial monitor** before running a script, otherwise the port is busy
- Warm the bench up for 10–15 min. Keep the support on the cell during every zero: it is part of the tare

## Workflow

### 1. Record the points: `measure_calib.py`

```
python measure_calib.py --port COM9
```

1. **Initial zero**: empty cell (support only), `--tare-s` seconds (default 3).
2. Type the mass in g.
3. **PLACE the mass**: placement is detected from the jump in value. The script then waits the settling time after placement for this mass (prediction bound at `--level`, from `stabilisation.json`), and records `--n-points` samples (default 1000, ~12.5 s at 80 Hz).
4. **REMOVE the mass**: removal is detected, then the script waits the return time (bound at `--level` for this mass **and** the actual load duration). While it waits you can already type the next mass.
5. Repeat from 2. Type `f` instead of a mass to finish: a **final zero** is measured.

Good practice: use several masses, go up **then down** (e.g. 500 → 2500 → 500) so the hysteresis can be estimated, and repeat the same mass a few times so the spread between placements can be estimated.

By default there is no zero between masses, so the load history is kept (needed for hysteresis). `--tare-each` adds a zero after every removal.

If the mass is removed during a recording, the point is discarded and the same mass is asked again after the return wait.

**Ctrl+C** (once) stops cleanly and saves what was measured. The final zero is then missing, so the zero-drift correction relies on the earlier zeros only. Don't close the window before "Data saved in …" appears.

Options:

| Option | Default | Meaning |
|---|---|---|
| `--port` | – | serial port (required) |
| `--baud` | 115200 | serial speed |
| `--level` | 95 | confidence of the waiting times: 95, 99, 99.9 or 99.99 |
| `--n-points` | 1000 | samples recorded per mass |
| `--tare-s` | 3 | duration of each zero measurement (s) |
| `--tare-each` | off | zero after every removal |
| `--fs` | 2500 | full scale (g); larger masses are refused |
| `--drift-dir` | `../drift` | where to find the serial tools and `stabilisation.json` |
| `--default-place`, `--default-removal` | 10, 20 | waits (s) used if no `stabilisation.json` is available |

### 2. Fit the model: `fit_model.py`

```
python fit_model.py                              # all runs/calib_*
python fit_model.py runs/calib_A runs/calib_B    # selected runs
python fit_model.py --deg 2 --mass-tol 0.01%     # force the degree, masses known to 0.01 %
python fit_model.py --mass-tol 0.05              # masses known to ±0.05 g
```

**Model**: `mass_g = f(x)`, polynomial of degree 1–3, with `x = raw_mean − zero(t)`. The zero is interpolated linearly in time between the zeros of the run (initial, between, final).

**Fit**: weighted least squares, weight = 1 / (u_mean² + u_between²). The degree is chosen by leave-one-out error: a higher degree is kept only if it is at least 20 % better (or forced with `--deg`). A lack-of-fit F test checks whether the degree is sufficient.

**Uncertainty budget** (1σ, in g), for a force measured as the mean of `n_avg` samples:

| Type | Component | Meaning |
|---|---|---|
| Random | `noise(m)` | single-sample noise, fitted as a + b·m, divided by √n_eff |
| Random | `between` | spread between repeated placements of the same mass (one-way ANOVA) |
| Epistemic | `fit(m)` | uncertainty of the fitted curve (coefficient covariance) |
| Epistemic | `model_form(m)` | difference between the selected degree and the next one (÷√3) |
| Systematic | `hysteresis` | half of the mean difference descending − ascending at the same mass |
| Systematic | `zero_drift` | zero drift during the session not removed by the interpolation |
| Systematic | `sessions(m)` | spread of the sensitivity between runs (needs several runs) |
| Systematic | `reference` | tolerance of the reference masses (`--mass-tol`) |

Systematic terms are bounds with a rectangular distribution (÷√3). Total `u(m)` = root sum of squares, expanded uncertainty **U = 2u ≈ 95 %**.

Outputs: `models/model_YYYYMMDD_HHMMSS/` (`model.json`, `budget.csv` with every component per mass and `n_avg`, `model.png`) and a copy in `models/latest.json`.

### 3. Live reading: `force_gui.py`

```
python force_gui.py --port COM9
python force_gui.py --demo                  # simulated load cell, no bench needed
python force_gui.py --model models/latest.json --window 1
```

Shows force (N) and mass (g) averaged over a sliding window, the expanded uncertainty U95 with its random / epistemic / systematic split, a stability indicator, the maximum force and a live plot (last 30 s). It can record to CSV. Without `--port` you pick the port and model in the window.

| Option | Default | Meaning |
|---|---|---|
| `--port`, `--baud` | – , 115200 | serial connection |
| `--model` | `models/latest.json` | model file. A `calibration.json` from `../drift/calibration_loadcell.py` also works, but without uncertainty |
| `--window` | 1.0 | averaging window (s) |
| `--tare-s` | 2.0 | tare duration (s) |
| `--drift-dir` | `../drift` | where to find the serial tools |
| `--demo` | off | simulated load cell (keys in the demo panel place / remove a mass) |

**Tare with the empty cell (support only) before measuring**: the model is applied to `raw − raw_tare`. The raw stream of every session is saved in `live_logs/live_YYYYMMDD_HHMMSS.csv`.

### Optional: plot the recorded points: `plot_points.py`

```
python plot_points.py                       # latest run in runs/
python plot_points.py runs/calib_YYYYMMDD_HHMMSS
python plot_points.py --save out.png        # save instead of showing
```
Top: the full raw signal with the recorded windows labelled by mass. Bottom: the points (`raw_mean` vs mass), error bars = `raw_sem`, light bars = `raw_std`.

### Optional: where to measure next: `suggest_next.py`

```
python suggest_next.py                                         # all runs/calib_*
python suggest_next.py --masses 250,500,1000,1500,2000,2500    # the weights you actually have
python suggest_next.py --range 100 2500 --n 8
```

Greedy I-optimal design: for each candidate mass it computes how much the variance of the fitted curve (averaged over `--range`) would drop if one more point were measured there, and picks the best gain per minute of bench time (waits from `stabilisation.json`). It uses degree = model degree + 1 so that the picks also protect against model-form error. It also checks what a design cannot fix: ascending vs descending points, replicates per mass, number of runs, number of zeros, and which masses to add to the drift tests.

It only reduces the **epistemic fit** term. Hysteresis, zero drift and session-to-session spread depend on the protocol (up/down passes, several days), not on the mass chosen.

## Data layout

```
measure_calib/
├── runs/calib_YYYYMMDD_HHMMSS/
│   ├── samples.csv       every sample, written live (nothing lost if it crashes)
│   ├── points.csv        one line per point, in measurement order
│   └── meta.json         settings and the waits used for each mass
├── models/
│   ├── model_YYYYMMDD_HHMMSS/   model.json, budget.csv, model.png
│   └── latest.json              copy of the latest model
└── live_logs/live_YYYYMMDD_HHMMSS.csv   raw stream recorded by force_gui.py
```

`points.csv` columns: `kind` (zero / load), `phase` (initial / between / final), `mass_g`, `raw_mean`, `raw_std`, `n`, `n_eff` (effective independent samples), `raw_sem` (= std/√n_eff), `slope_counts_s`, `t_start`, `t_end`, and for loads `t_on`, `t_off`, `load_duration_s`, `wait_place_s`, `wait_removal_s`.

## Using the results in your own code

```python
from measure_calib import load_points
pts = load_points("runs/calib_20261202_175152")
loads = [p for p in pts if p["kind"] == "load"]

from fit_model import load_model
to_newton, uncertainty = load_model("models/latest.json")
F = to_newton(raw, raw_tare)              # N   (raw_tare = empty-cell mean of the current session)
u = uncertainty(F, n_avg=100)             # components in N: u["total"], u["U95"]
```

## Caveats

- The model in `models/latest.json` comes from **one calibration run** and is a **cubic**. With a single run the `sessions` term cannot be estimated, so the budget is incomplete and a cubic from few points may overfit. Record several runs (ideally on different days) and refit.
- The waiting times come from `../drift/runs/stabilisation.json`. Masses outside the range tested there trigger an "outside the measured range" warning (extrapolation): add drift tests near them. Bad drift runs (e.g. the 2111 g run with −242 g) distort those times: clean them with `../drift/clean_runs.py` and rerun `stabilisation.py`.
- The zero shifts by a few tenths of a gram after each load / unload, hence the tare before each measurement.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `could not open port` | Serial monitor or another script uses the port |
| Stuck on "REMOVE the mass" | The mass isn't fully off the support (removal needs 20 consecutive samples back near zero), or the console is paused: press Esc (QuickEdit), then check the USB cable |
| "the mass was removed during the recording" | You removed it too early: wait for the recording to finish, the point is asked again |
| "not settled after 30 s, continuing anyway" | Support still moving after placement: wait before the next mass, check the rig is rigid |
| `No data for X s` | Loose contact, PC asleep, or someone clicked in the PowerShell window |
