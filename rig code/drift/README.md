# Finger test bench – load cell acquisition

Tools to measure force with a load cell (TAL220B + NAU7802) on an Arduino, calibrate it, and characterise its drift and settling time. The servo part (Feetech HLS3606M) is already in the firmware but only becomes active on a board with a second hardware UART.

## Contents

| File | What it does |
|---|---|
| `../bench_acquisition/bench_acquisition.ino` | Arduino firmware: reads the NAU7802 at 80 SPS (and the servo on Mega/ESP32), streams timestamped CSV lines over USB |
| `calibration_loadcell.py` | Simple static multi-point calibration with known masses, fits degree 1–3 models. The newer dynamic method with an uncertainty budget is in `../measure_calib/` |
| `test_drift.py` | Drift test: creep under a constant load, then return to zero after removal |
| `stabilisation.py` | Settling times from all drift tests, modelled against mass and load duration, with Student prediction bounds |
| `clean_runs.py` | Moves failed runs to a trash folder |
| `plot_mass_summary.py` | Mean drift and mean settling times versus mass (± std), from `history_drift.csv` and `stabilisation.csv` |

All scripts use the `runs/` folder next to the script, so they can be launched from any directory (e.g. `python drift\clean_runs.py` from the project root).

## Hardware

**Load cell → NAU7802**

| Wire | Pin |
|---|---|
| Red | E+ |
| Black | E− |
| Green | A+ |
| White | A− |

Colours vary between manufacturers, so check the datasheet. If the reading goes down when you press, that's fine: the calibration handles a negative slope.

**NAU7802 → Arduino**

| NAU7802 | Uno / Nano | Mega | ESP32 |
|---|---|---|---|
| VCC | 3.3V | 3.3V | 3.3V |
| GND | GND | GND | GND |
| SDA | A4 | 20 | GPIO 21 |
| SCL | A5 | 21 | GPIO 22 |
| INT (DRDY) | D2 | 2 | GPIO 4 |

**Servo (Mega/ESP32 only)**: half-duplex bus through an adapter (Feetech URT-1 or a 74HC126 buffer). Mega: Serial1 (RX1 19, TX1 18). ESP32: Serial2 (RX 16, TX 17). The Uno has no spare hardware UART, so the servo code is compiled out on it.

Unplug USB before touching any wire. Breadboard contacts are the main source of trouble on this bench: solder the wires or use screw terminals.

## Setup

1. Arduino IDE: install the library **SparkFun Qwiic Scale NAU7802**, then upload `bench_acquisition.ino`. The board is detected at compile time.
2. Python 3.10+:
   ```
   python -m pip install pyserial numpy matplotlib scipy
   ```
3. Check the firmware in the serial monitor (115200 baud on Uno). You should see `INT pin OK (~40 edges in 0.5 s)` and `READY`. Type `s` and `D,...` lines should scroll. **Close the serial monitor** before running any Python script, otherwise the port is busy.

## Firmware

Output, one line per sample:
```
D,t_us,raw_adc,servo_ok,position,speed,current,temperature
```
Lines starting with `I,` are info, `E,` are errors.

Commands (letter + Enter): `s` start streaming, `x` stop, `m` toggle servo reading, `a` re-run the ADC internal calibration, `?` info.

Robustness features:
- If the INT pin doesn't answer (or picks up noise), the firmware falls back to polling and still runs at 80 Hz.
- I2C timeout, so a loose wire can't freeze the bus forever.

Sample rate is set by `NAU_SAMPLE_RATE` (80 SPS by default, 320 SPS possible but noisier). The NAU7802's internal clock isn't exact, so expect 75–80 Hz.

## Typical workflow

Let the bench warm up for 10–15 minutes before measuring. Keep the support (13 g) on the cell during every zero: it's then included in the tare.

### 1. Drift test

```
python test_drift.py --port COM9
```
1. Type the mass you will use.
2. 30 s baseline with the cell empty.
3. Put the mass on. Placement is detected from the jump. Every 15 s the terminal shows creep and slope, and it beeps when creep has stabilised.
4. Remove the mass and press Enter. Removal is also detected automatically.
5. The script stops by itself once the signal is back to zero and stable.

Repeat with different masses (e.g. 250 to 2500 g) and different load durations (e.g. ~30 s and ~2 min). About 10 runs gives usable statistics.

Re-run the analysis of a test: `python test_drift.py --analyse runs\drift_YYYYMMDD_HHMMSS`

### 2. Clean up failed runs

```
python clean_runs.py            # dry run, lists what would be removed
python clean_runs.py --apply    # moves failed runs to runs/_trash/
python clean_runs.py --empty-trash
```
A run counts as failed if it is shorter than 2 min, has fewer than 2000 points, has no removal detected, or had a false removal.

### 3. Settling times

```
python stabilisation.py --band 0.5
```
For each run it measures:
- `t_place`: time from placement until the signal is stable under load (i.e. how long to wait before reading a force),
- `t_removal`: time from removal until the signal is stable at zero (i.e. how long to wait before the next measurement).

"Stable" means the 2 s sliding mean is inside the band around the final value **and** the regression slope is below the threshold, both held for 10 s. The slope threshold is automatic by default (1.5 × the 99.5th percentile of the slope at the end of the run).

Then it fits `t` against mass (and load duration for the return), picks the model with the lowest leave-one-out error, and gives Student prediction bounds at 95 %, 99 %, 99.9 % and 99.99 %.

Useful options:
Runs can be excluded by passing only the ones you want: `python stabilisation.py runs\drift_A runs\drift_B ...`. Disturbed runs (e.g. a mass knocked during placement) inflate the slope threshold and the settling times, so check the plot before trusting the models.

```
--band -0.5 0.5          band in g (MIN MAX, or one value for ±)
--slope 0.2              fixed slope threshold in g/s (default: auto)
--criterion band         band only (also: slope, noise, band+slope)
--model log-mass         force a model (constant, log-mass, mass, log-mass+duration)
--window 2 --hold 10     window and hold time in s
```

### 4. Summary plot

```
python plot_mass_summary.py
python plot_mass_summary.py --abs                         # |creep| instead of signed creep
python plot_mass_summary.py --exclude drift_20261202_162605
python plot_mass_summary.py --max-hold 200                # only runs with hold <= 200 s
```
Groups the runs by mass and plots the mean ± std of the creep and of the settling times.

### 5. Static calibration (simple)

For a dynamic calibration with settling-time-aware waits and an uncertainty budget, use `../measure_calib/` instead.

```
python calibration_loadcell.py --port COM9 --settle 5 --avg 5
```
1. Zero with the cell empty (support only).
2. Put known masses one at a time and type each value in grams. Go up then down (e.g. 500 → 2500 → 500) to see hysteresis.
3. Type `f`, then take the final zero.

Drift of the zero during the session is corrected linearly. The script compares degree 1, 2 and 3 fits with leave-one-out error and keeps a higher degree only if it is at least 20 % better. If the residuals on the plot form an arc, a degree 2 is justified. If they are scattered, it's noise or hysteresis.

Refit an old calibration without measuring again:
```
python calibration_loadcell.py --refit runs\YYYYMMDD_HHMMSS --deg 2
```

## Data layout

Every run gets its own folder. Raw samples are written before any analysis, so nothing is lost if a script crashes.

```
runs/
├── YYYYMMDD_HHMMSS/          calibration
│   ├── raw_samples.csv       every sample
│   ├── points.csv            one line per point (mean, std, drift)
│   ├── meta.json             settings + note
│   ├── calibration.json      fitted models + selected one
│   └── calibration.png
├── drift_YYYYMMDD_HHMMSS/    drift test
│   ├── samples.csv           every sample, written live
│   ├── events.json           placement, removal, messages
│   ├── resume.json           creep, return time, noise
│   └── drift.png
├── history.csv               one line per calibration
├── history_drift.csv         one line per drift test
├── stabilisation.json        settling models (read by other programs)
├── stabilisation.csv
└── stabilisation.png
```

## Using the results in other scripts

```python
# Force from raw ADC counts
from calibration_loadcell import load_calibration
to_newton = load_calibration("runs/20261202_160000/calibration.json")
force_N = to_newton(raw, raw_tare)        # raw_tare: cell empty, measured at the start of each session

# How long to wait
from stabilisation import wait_times
t_place, t_removal = wait_times("95", mass=1500, load_duration=30)   # levels: "95", "99", "99.9", "99.99"

# Raw data of a drift test
from test_drift import load_run
t, raw, mass_g, events = load_run("runs/drift_20261202_142627")
```

`wait_times` raises an error if the model depends on mass or load duration and you don't give it, and warns when you ask for a value outside the tested range.

## Results so far

From seven drift tests at 341–2111 g (about 2–5 min each, band ±0.5 g):
- noise: about 0.2 g per sample with the cell empty, 0.3–0.8 g under load (the support is a bit flexible and oscillates),
- creep: from −1.3 to +1.6 g over 2–5 min (≤ 0.16 %) in normal runs. The 2111 g run (−242 g) is a mechanical disturbance, not creep, and an earlier 11 min test at 1091 g showed +16.9 g, so creep grows with hold time,
- after placement: stable in 1–4 s for 341–1094 g, 9.5 s at 2111 g,
- after removal: back within the band in 1–7 s, with a zero shift of −0.2 to +0.3 g. **Tare before each measurement.**

The selected model depends on which runs are included (with so few runs, one outlier changes it): rerun `stabilisation.py` after adding or removing runs. These numbers will change once the support is stiffer and more masses have been tested.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `E,NAU7802 not found` | SDA/SCL swapped, no 3.3 V, headers not soldered. Run an I2C scanner: the NAU7802 is at 0x2A |
| Reading doesn't react when pressing, A+/A− around 0 V | No excitation reaching the cell: check the red wire contact. Expect ~3.3 V on E+ and ~1.65 V on A+ and A− |
| `could not open port 'COMx': Access denied` | Port already used by the serial monitor or a previous script still running |
| `No data for X s` | Loose contact (often when placing the mass), PC went to sleep, or someone clicked in the PowerShell window (QuickEdit pauses the program) |
| 50 Hz instead of 80 Hz | INT pin not connected. The new firmware switches to polling and gets 80 Hz anyway |
| `ModuleNotFoundError` | `python -m pip install <module>` with the same Python that runs the script |
| False removal detected right after placing the mass | Old version of `test_drift.py`; the current one waits for the value to settle first |

Disable sleep on lid close (Windows: "Choose what closing the lid does" → Do nothing when plugged in) before long tests.
