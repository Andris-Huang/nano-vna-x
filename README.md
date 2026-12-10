# EE217B project: X-parameter / harmonic VNA bench

Bench measurements of a DUT's fundamental and harmonic response (amplitude and phase) with lab signal
generators, mixers, an SRD comb receiver, a lock-in, a FieldFox and an oscilloscope. Also holds the
calibration and de-embedding scripts and the summary figures. The custom receiver board is
"Nano_VNA_X" (Altium).

The current bench is **bench_v3** (12/09/2026): see [Bench v3](#bench-v3-current) below.

## Folder layout

| Folder | Contents |
|---|---|
| `src/instruments/` | Instrument drivers and measurement engines: signal generators, scope, FieldFox, SR830, bench_v2/v3 |
| `src/plotting/` | Analysis, calibration (OSL, SOLT/SOLR, thru), de-embedding, plot views and diagram makers |
| `test_codes/` | Runnable measurement sequences and GUIs (one script per test) |
| `configs/` | Sweep settings (`default.json`, `h2_*.json`) and the cal-kit stand-in definition |
| `data/<MMDDYYYY>/` | Raw data by date; `data/lumped_test_v0/` is the main reference dataset (has its own README) |
| `figure/` | Bench and board block diagrams (`bench_v3.png` is the current wiring) |
| `summary/` | Summary decks (`.pptx`) and `summary/figures/` (see its README) |
| `logs/` | Bench notes |
| `PCB/` | Board BOMs and order cross-checks (the Altium project itself is in `C:/Users/Public/Documents/Altium/Nano_VNA_X`) |

Run everything **from the project root**, e.g. `python test_codes/bench_v3_gui.py` or
`python src/plotting/make_bench_v3_diagram.py`. Each script adds `src/instruments` and `src/plotting`
to `sys.path` itself, so no install step is needed. Nothing in `src/` imports from `test_codes/`.

## Requirements

Python 3 (Windows bench PC) with:

```
numpy scipy matplotlib PySide6 h5py pyvisa scikit-rf python-pptx
```

PySide6 is only needed for the bench_v3 GUI, h5py for its waveform files, scikit-rf for the Touchstone
and SOLT work, python-pptx for the summary decks.

## Instruments (instrument LAN, 169.254.x.x)

| Instrument | Address | Role on bench_v3 |
|---|---|---|
| Agilent N5181A MXG | 169.254.1.12 | RF source (0 to +6 dBm, 100 kHz-3 GHz) |
| Agilent E4438C ESG | 169.254.1.10 | LO source (+10 dBm default, +16 dBm cap, 100 kHz-6 GHz) |
| Agilent DSO5014A scope | 169.254.254.254 | CH1 phase reference IF, CH2 DUT IF, CH3 power detector |
| Keysight FieldFox N9918B | 169.254.1.13:5025 | VNA / spectrum analyzer (earlier benches) |
| SR830 lock-in | GPIB0::8 (VISA) | earlier heterodyne benches |

Sockets bind to the PC's instrument-LAN address (169.254.105.229) because Tailscale also claims the
169.254 route. `python test_codes/check_instruments.py` lists what the PC can see.

## Bench v3 (current)

Wiring (`figure/bench_v3.png`, made by `src/plotting/make_bench_v3_diagram.py`):

- **RF**: N5181A -> splitter. P1 -> LNA -> on-board RF comb (BPF + SRD) -> Mixer A.
  P2 -> splitter -> power detector (ZX47-40-S+) -> scope CH3, and -> DUT port 1. DUT port 2 -> Mixer B.
- **LO**: E4438C -> 4-way splitter (ports 3, 4 terminated). Port 1 -> LO comb 1 -> Mixer A,
  port 2 -> LO comb 2 -> Mixer B.
- **IF**: Mixer A -> scope CH1 (phase reference), Mixer B -> scope CH2 (DUT), both 50 ohm, 0 V offset
  (forced at the start of every scan and live run).

Detection methods (selected in the GUI):

| Method | LO | Where harmonic n lands | Captures per point |
|---|---|---|---|
| Harmonic mixing | f_RF - IF | n x IF (20, 40, 60 MHz ...) | 1 |
| Heterodyne | n x f_RF - IF | IF (20 MHz) | 1 per harmonic, n <= 2 (LO <= 6 GHz) |

Key quantities per harmonic n: `amp_db = P(CH2_n) - P_det` and `phase_deg = angle(CH2_n) - angle(CH1_n)`.
For harmonic mixing, `phase_xp_deg = angle(CH2_n) - n*angle(CH1_1)` is also available (X-parameter style);
it is undefined for heterodyne. The detector reads `P_det = A(f) - 40*V` dBm.

### GUI

```
python test_codes/bench_v3_gui.py            # real instruments
python test_codes/bench_v3_gui.py --demo     # simulated bench, no instruments touched
python test_codes/bench_v3_gui.py --load data/<date>/bench_v3/<scan>.npz
```

- **Scan** tab: frequency x power grid, P_LO, IF offset, harmonics, averages, save mode
  ("all points" writes every raw record to `<scan>_wave.h5`; "key data only" saves just the results).
- **Live** tab: continuous capture; change f_RF, IF offset, P_RF, P_LO, harmonics etc. while running.
- **Views**: DUT (CH2) and Reference (CH1) time domain + FFT amplitude/phase, harmonic vs frequency,
  raw unwindowed FFT, and maps. A sweep progress bar with ETA sits under the P_det readout.
- RF and LO stay off until a scan or live run is started and confirmed.
- The GUI version (`GUI_VERSION`) and its changelog are at the top of `test_codes/bench_v3_gui.py`.

Scan output goes to `data/<MMDDYYYY>/bench_v3/` (`.npz` results + `_meta.json`, optional `_wave.h5`).
The engine is `src/instruments/bench_v3_scan.py` (built on `bench_v2.py` / `bench_v2_scan.py`);
it can also be driven from Python without the GUI (`run_scan`, `LiveSession`).

## Earlier benches and scripts

- **bench_v2** (12/08): same receiver with the sources swapped; `test_codes/bench_v2_gui.py`,
  `test_codes/bench_v2_sweep.py`, plots in `src/plotting/plot_bench_v2_*.py`.
- **Lock-in heterodyne S11/S21** (11/03-11/06): `src/instruments/heterodyne.py`, `test_codes/s11_run.py`,
  `test_codes/cal_run.py`; calibration in `src/plotting/cal_*.py`. Note that the lock-in reads
  conj(S11) because LO + offset sits above RF.
- **FieldFox**: `src/instruments/ff_sweep.py`, `ff_s2p.py` (Touchstone), `ff_sa_spectrum.py`; software
  SOLT/SOLR in `src/plotting/solt_cal.py`.
- **Component characterization** on the FieldFox SA: `test_codes/mixer_sweep.py`,
  `amp_harmonics.py`, `srd_harmonics.py`, `comb_char.py`, `lo_power_sweep.py`, each with an
  `src/plotting/analysis_*.py` counterpart.
- **lumped_test_v0** (11/06): main reference dataset and de-embedding (`src/plotting/deembed_lumped_v0.py`);
  see `data/lumped_test_v0/README.md`.
- **Summary figures**: `python src/plotting/make_summary_figures.py` -> `summary/figures/`.

## Known issues / to check

- Heterodyne H2 needs a ~4.9 GHz LO through the on-board LO combs; their BPF may block it.
  Check with one live heterodyne capture at 2.45 GHz before trusting H2.
- Scope CH3 (detector) should be 1 Mohm, 0.25 V/div, BW limit on (the "Apply scope preset" option);
  P_det is unreliable otherwise.
- The E4438C did not answer a frequency-range query on 12/09; its range is taken from `siggen.py`.
