"""Formal run: one standard (open / short / load / thru) or the DUT per call.
The measurement scheme is the same for reflection and transmission; for S21 the
wiring is changed by hand and "thru" is used as the standard. Files are s11_* either way.

Settings come from a JSON config in configs/ (default: configs/default.json);
any command-line option overrides the config. Data go to data/<mmddyyyy>/<run>/
(run1 by default), together with a *_meta.json per call and a run_log.csv.

Setup (11/04/2026, shared LO): the RF MXG (.12) is split to the DUT and to the
LO port, the ESG (.10) is LO+offset at harmonic*f + offset.

Sweep order: RF power is the outer loop (LO+offset power fixed). For each power:
set the power -> auto-range the lock-in (coarse pre-scan at that power) -> sweep the
frequency -> save one CSV for that power -> next power. During the sweep every point
is checked for the OVLD flags (input/filter/output overload); on overload the point
is re-measured, and if it is still overloaded the range is raised step by step until
it is clean. The range of each point is in the CSV column sens_V. A progress bar
shows the ETA, and Ctrl+C saves the points taken so far as *_partial.csv.

    set PY=C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe
    %PY% s11_run.py open                       # defaults from configs/default.json
    %PY% s11_run.py short
    %PY% s11_run.py load
    %PY% s11_run.py dut
    %PY% s11_run.py thru --run run2            # through standard (S21 wiring)
    %PY% s11_run.py s21_dut                    # DUT in the S21 wiring (files s11_s21_dut_*)
    %PY% s11_run.py open --dry-run             # print the plan, touch no instrument
    %PY% s11_run.py dut --config myconfig      # configs/myconfig.json
    %PY% s11_run.py dut --start 1.2GHz --stop 1.8GHz --points 121 --rf-power 10
    %PY% s11_run.py open --harmonic 2          # LO+offset at 2f + 25 kHz
    %PY% s11_run.py open --power-sweep         # RF +5, +8, +11, +14 dBm (config defaults)
    %PY% s11_run.py open --power-sweep --ps-start 5 --ps-stop 15 --ps-step 2.5
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(HERE, "configs")
STANDARDS = ("open", "short", "load", "thru", "dut", "s21_dut")  # s21_dut: DUT in the S21 (thru) wiring
# instrument frequency ranges (Hz): MXG N5181A for RF/LO, ESG E4438C for LO+offset
MXG_RANGE = (100e3, 3e9)
ESG_RANGE = (100e3, 6e9)
# end-of-run sounds (Windows winsound; falls back to the terminal bell elsewhere).
# An original chiptune-style "level clear" fanfare, and a short descending tone for aborts.
BEEP = True
DONE_TUNE = [(523, 80), (659, 80), (784, 80), (1047, 120), (0, 60), (784, 80), (1047, 80), (1319, 320)]
FAIL_TUNE = [(440, 180), (370, 180), (294, 420)]


def play(tune, enabled=True):
    if not enabled:
        return
    try:
        import winsound
        for freq, ms in tune:
            if freq:
                winsound.Beep(freq, ms)
            else:
                time.sleep(ms / 1000)
    except Exception:   # not on Windows / no sound device: terminal bell instead
        print(chr(7), end="", flush=True)


SENS_V = [2e-9, 5e-9, 1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5,
          2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1,
          0.2, 0.5, 1.0]


def parse_freq(s):
    """'1e9', '1GHz', '1.5 GHz', '500MHz', '250k' -> Hz."""
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([kKmMgG]?)(?:[hH][zZ])?\s*", str(s))
    if not m:
        raise argparse.ArgumentTypeError(f"cannot parse frequency {s!r}")
    return float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]


def load_config(name):
    path = name if os.path.isfile(name) else os.path.join(
        CONFIG_DIR, name if name.endswith(".json") else name + ".json")
    if not os.path.isfile(path):
        sys.exit(f"config not found: {name} (looked in {CONFIG_DIR})")
    with open(path) as fh:
        cfg = json.load(fh)
    cfg.pop("_notes", None)
    return cfg, path


def power_list(c):
    if not c["power_sweep"]:
        return [float(c["rf_power_dbm"])]
    a, b, step = c["power_sweep_start_dbm"], c["power_sweep_stop_dbm"], c["power_sweep_step_dbm"]
    if step <= 0 or b < a:
        sys.exit("power sweep needs step > 0 and stop >= start")
    return [round(float(p), 3) for p in np.arange(a, b + 1e-9, step)]


def validate(c, powers):
    from heterodyne import RF_POWER_MAX_DBM, RF_POWER_MIN_DBM
    err = []
    if not c["start_hz"] < c["stop_hz"]:
        err.append("start must be below stop")
    if int(c["points"]) < 2:
        err.append("points must be >= 2")
    if int(c["harmonic"]) < 1:
        err.append("harmonic must be >= 1")
    for f in (c["start_hz"], c["stop_hz"]):
        if not MXG_RANGE[0] <= f <= MXG_RANGE[1]:
            err.append(f"RF {f/1e9:g} GHz outside MXG range 0.0001-3 GHz")
    lo_off_max = int(c["harmonic"]) * c["stop_hz"] + c["offset_hz"]
    if lo_off_max > ESG_RANGE[1]:
        err.append(f"LO+offset would reach {lo_off_max/1e9:.6f} GHz, above the ESG's 6 GHz")
    for p in powers:
        if not RF_POWER_MIN_DBM <= p <= RF_POWER_MAX_DBM:
            err.append(f"RF power {p:+g} dBm outside {RF_POWER_MIN_DBM:+g}..{RF_POWER_MAX_DBM:+g} dBm")
    if not -20 <= c["lo_offset_power_dbm"] <= 20:
        err.append("LO+offset power outside -20..+20 dBm")
    sens = c.get("lockin_sensitivity_V")
    if sens is not None and sens != "auto" and sens not in SENS_V:
        err.append(f"lockin_sensitivity_V must be \"auto\", null or one of {SENS_V}")
    if c.get("lockin_slope_db_oct") not in (None, 6, 12, 18, 24):
        err.append("lockin_slope_db_oct must be 6, 12, 18, 24 or null")
    if err:
        sys.exit("invalid settings:\n  " + "\n  ".join(err))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("standard", choices=STANDARDS, help="what is connected: open / short / load / thru / dut / s21_dut")
    p.add_argument("--config", default="default", help="config name in configs/ or a path (default: default)")
    p.add_argument("--run", help="output subfolder, e.g. run1")
    p.add_argument("--start", type=parse_freq, help="start frequency, e.g. 1GHz or 1e9")
    p.add_argument("--stop", type=parse_freq, help="stop frequency, e.g. 2GHz or 2e9")
    p.add_argument("--points", type=int)
    p.add_argument("--rf-power", type=float, help="RF output (dBm); with shared LO this also drives the LO port")
    p.add_argument("--lo-power", type=float, help="LO+offset output (dBm); also the separate LO if not shared")
    p.add_argument("--harmonic", type=int, help="LO+offset at harmonic*f + offset")
    p.add_argument("--offset", type=parse_freq, help="IF offset, e.g. 25k")
    p.add_argument("--n-avg", type=int)
    p.add_argument("--step-wait", type=float, help="minimum wait after each frequency step (s)")
    p.add_argument("--sens", help='SR830 full scale in V (e.g. 0.2), or "auto" (pre-scan auto-range per power)')
    p.add_argument("--no-ovld-autorange", action="store_true",
                   help="do not raise the range on OVLD during the sweep (flag the point only)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--power-sweep", dest="power_sweep", action="store_true", default=None,
                   help="one frequency sweep per RF power")
    g.add_argument("--no-power-sweep", dest="power_sweep", action="store_false")
    p.add_argument("--ps-start", type=float, help="power sweep start (dBm)")
    p.add_argument("--ps-stop", type=float, help="power sweep stop (dBm)")
    p.add_argument("--ps-step", type=float, help="power sweep step (dB)")
    p.add_argument("--separate-lo", action="store_true", help="use the separate LO MXG (.11) instead of the split RF")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    p.add_argument("-y", "--yes", action="store_true", help="do not wait for Enter before sweeping")
    p.add_argument("--no-beep", action="store_true", help="no sound when the run finishes or aborts")
    a = p.parse_args()

    c, cfg_path = load_config(a.config)
    for key, val in (("run", a.run), ("start_hz", a.start), ("stop_hz", a.stop), ("points", a.points),
                     ("rf_power_dbm", a.rf_power), ("harmonic", a.harmonic), ("offset_hz", a.offset),
                     ("n_avg", a.n_avg), ("step_wait_s", a.step_wait), ("lockin_sensitivity_V", a.sens),
                     ("power_sweep", a.power_sweep), ("power_sweep_start_dbm", a.ps_start),
                     ("power_sweep_stop_dbm", a.ps_stop), ("power_sweep_step_dbm", a.ps_step)):
        if val is not None:
            c[key] = val
    if c.get("lockin_sensitivity_V") not in (None, "auto"):
        c["lockin_sensitivity_V"] = float(c["lockin_sensitivity_V"])
    c.setdefault("autorange_points", 21)
    c.setdefault("autorange_headroom", 2.0)
    c.setdefault("overload_autorange", True)
    c.setdefault("power_settle_s", 0.0)
    c.setdefault("beep", True)
    if a.no_beep:
        c["beep"] = False
    global BEEP
    BEEP = bool(c["beep"])
    if a.no_ovld_autorange:
        c["overload_autorange"] = False
    if a.lo_power is not None:
        c["lo_offset_power_dbm"] = c["lo_power_dbm"] = a.lo_power
    if a.separate_lo:
        c["shared_lo"] = False
    powers = power_list(c)
    validate(c, powers)

    from heterodyne import DATA_DIR
    out_dir = os.path.join(DATA_DIR, c["run"])
    h = int(c["harmonic"])
    label = a.standard + (f"_h{h}" if h > 1 else "")
    step = (c["stop_hz"] - c["start_hz"]) / (c["points"] - 1)
    do_bg = bool(c["background"]) and not c["shared_lo"]

    print(f"config      {cfg_path}")
    print(f"standard    {a.standard.upper()}   -> {out_dir}")
    print(f"sweep       {c['start_hz']/1e9:g}-{c['stop_hz']/1e9:g} GHz, {c['points']} pts "
          f"({step/1e6:g} MHz step), n_avg {c['n_avg']}")
    print(f"RF          {', '.join(f'{x:+g}' for x in powers)} dBm"
          + ("  (split: also drives the LO port)" if c["shared_lo"] else ""))
    if not c["shared_lo"]:
        print(f"LO          {c['lo_power_dbm']:+g} dBm (separate MXG .11)")
    print(f"LO+offset   {c['lo_offset_power_dbm']:+g} dBm at {h} x f + {c['offset_hz']/1e3:g} kHz "
          f"({(h*c['start_hz']+c['offset_hz'])/1e9:.6f}-{(h*c['stop_hz']+c['offset_hz'])/1e9:.6f} GHz)")
    sens = c.get("lockin_sensitivity_V")
    print(f"lock-in     TC {c.get('lockin_tc_s') or 'front panel'}"
          + (" s" if c.get("lockin_tc_s") else "") + f", slope {c.get('lockin_slope_db_oct') or 'front panel'}"
          + f", step wait {c['step_wait_s'] if c['step_wait_s'] is not None else 'auto'}"
          + (" s" if c["step_wait_s"] is not None else "") + ", sensitivity "
          + (f"auto per RF power ({c['autorange_points']}-pt pre-scan, headroom x{c['autorange_headroom']:g})"
             if sens == "auto" else "front panel" if sens is None else f"{sens:g} V")
          + f"; OVLD recovery {'on' if c['overload_autorange'] else 'off'}")
    print(f"background  {'RF-off sweep first' if do_bg else 'none (shared LO)' if c['shared_lo'] else 'none'}")
    if a.dry_run:
        return

    if not a.yes:
        input(f"\nConnect {a.standard.upper()} and press Enter to start (Ctrl+C to abort) ")

    from heterodyne import HeterodyneSetup
    import cal_run

    started = datetime.now()
    records = []
    with HeterodyneSetup(offset_hz=c["offset_hz"], lo_power_dbm=c["lo_power_dbm"],
                         lo_offset_power_dbm=c["lo_offset_power_dbm"], shared_lo=c["shared_lo"],
                         step_wait_s=c["step_wait_s"], harmonic=h, data_dir=out_dir) as hs:
        sens = c.get("lockin_sensitivity_V")
        hs.set_lockin(tc_s=c.get("lockin_tc_s"), slope_db_oct=c.get("lockin_slope_db_oct"),
                      sensitivity_V=None if sens == "auto" else sens)
        print(f"lock-in TC {hs.tc_s*1e3:g} ms, sensitivity {'auto per power' if sens == 'auto' else f'{hs.sensitivity_V:g} V'}, "
              f"OVLD recovery {'on' if c['overload_autorange'] else 'off'}, "
              f"min wait after step {hs.min_step_wait_s*1e3:.0f} ms; "
              f"LO+offset reads {hs.lo_offset.get_power():+.2f} dBm")
        meta_inst = {g.name: g.idn for g in hs.gens}
        meta_inst["lockin"] = hs._q("*IDN?")

        # fail fast if the lock-in cannot lock to the IF reference (e.g. a cable off, or
        # the reference IF too weak for this harmonic) instead of timing out every point
        pf = np.array([c["start_hz"], 0.5 * (c["start_hz"] + c["stop_hz"]), c["stop_hz"]])
        lock = hs.check_lock(pf, max(powers))
        print(f"reference-lock check at RF {max(powers):+g} dBm, harmonic {h}:")
        for f_, flo, ok_, ref_, r_ in lock:
            print(f"   RF {f_/1e9:.4f} GHz, LO+offset {flo/1e9:.6f} GHz: "
                  + (f"locked, ref {ref_:.0f} Hz, R {r_*1e3:.2f} mV" if ok_ else "NO LOCK"))
        if not any(x[2] for x in lock):
            play(FAIL_TUNE, BEEP)
            sys.exit(f"\nABORTED: the SR830 does not lock to the {c['offset_hz']/1e3:g} kHz IF reference at any test "
                     f"frequency (harmonic {h}). Generators are set; check the reference path: reference-mixer IF "
                     f"-> SR830 REF IN, the RF/LO split into the reference mixer, LO+offset into both mixers"
                     + (", and whether the reference mixer gives enough IF at this harmonic" if h > 1 else "")
                     + ". The SR830 front panel shows UNLOCK while this persists.")
        if not all(x[2] for x in lock):
            print("warning: no lock at some test frequencies; those points will be NaN (flag ref_unlock)")

        background = None
        if do_bg:
            print("\n--- RF-off background ---")
            _, background = hs.background_sweep(c["start_hz"], c["stop_hz"], c["points"], n_avg=c["n_avg"])
            records.append(dict(kind="background", rf_power_dBm=None, csv=hs.last_csv,
                                flagged=sum(bool(r["flags"]) for r in background), sensitivity_V=hs.sensitivity_V))

        ar_kw = ({"points": int(c["autorange_points"]), "headroom": float(c["autorange_headroom"])}
                 if sens == "auto" else None)
        n_ar = ar_kw["points"] if ar_kw else 0
        per_pt = hs.min_step_wait_s + hs.settle_s + c["n_avg"] * hs.tc_s + 0.06
        n_pts = len(powers) * (c["points"] + n_ar)
        print(f"\n--- {a.standard}: {len(powers)} RF power(s) x ({c['points']} frequencies"
              + (f" + {n_ar}-pt auto-range" if n_ar else "") + f") = {n_pts} points, "
              f"power is the outer loop; rough estimate {n_pts*per_pt/60:.1f} min ---")
        f_all = np.linspace(c["start_hz"], c["stop_hz"], c["points"])

        def power_done(pw, rows, csv_path, info):
            if not rows:
                return
            r_rel = [r["R_V"] / r["sens_V"] for r in rows if np.isfinite(r["R_V"])]
            r_max = np.nanmax([r["R_V"] for r in rows]) if r_rel else np.nan
            n_ovl = sum(hs._ovld(r) for r in rows)
            n_unl = sum("ref_" in r["flags"] for r in rows)
            ranges = sorted({r["sens_V"] for r in rows})
            print(f"RF {pw:+g} dBm: {os.path.basename(csv_path)}: max R {r_max:.3g} V "
                  f"(peak {max(r_rel)*100 if r_rel else float('nan'):.0f} % of full scale), "
                  f"full scale {', '.join(f'{x*1e3:g}' for x in ranges)} mV, "
                  f"{len(info['range_changes'])} OVLD range change(s), {n_ovl} points still overloaded, "
                  f"{n_unl} unlocked")
            if n_ovl:
                print("WARNING: overload remained on some points (even at the largest range tried)")
            if not a.no_plot and csv_path and not csv_path.endswith("_partial.csv"):
                try:
                    cal_run.plot(f_all, rows, label, csv_path[:-4] + ("_phase.png" if c["shared_lo"] else "_deembed.png"),
                                 jumps=not c["shared_lo"])
                except Exception as e:  # never lose a sweep to a plotting problem
                    print("plot failed:", e)
            records.append(dict(kind="sweep", rf_power_dBm=pw, csv=csv_path,
                                flagged=sum(bool(r["flags"]) for r in rows), overload=n_ovl, unlocked=n_unl,
                                max_R_V=float(r_max), sensitivity_V=ranges[0] if len(ranges) == 1 else ranges,
                                autorange=info["autorange"], range_changes=info["range_changes"]))

        hs.power_outer_sweep(c["start_hz"], c["stop_hz"], c["points"], powers, n_avg=c["n_avg"], label=label,
                             background=background, autorange=ar_kw,
                             overload_recover=bool(c["overload_autorange"]), on_power_done=power_done,
                             power_settle_s=float(c["power_settle_s"]))
        lockin = dict(tc_s=hs.tc_s, settle_s=hs.settle_s, min_step_wait_s=hs.min_step_wait_s,
                      sensitivity_mode=sens, autorange_kw=ar_kw, overload_autorange=bool(c["overload_autorange"]))

    meta = dict(standard=a.standard, label=label, started=started.isoformat(timespec="seconds"),
                finished=datetime.now().isoformat(timespec="seconds"), config_file=cfg_path,
                settings=c, rf_powers_dBm=powers, lockin=lockin, instruments=meta_inst,
                files=[dict(r, csv=os.path.basename(r["csv"])) for r in records],
                command=" ".join(sys.argv))
    meta_path = os.path.join(out_dir, f"s11_{label}_{started:%H%M%S}_meta.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print("\nsaved", meta_path)

    log = os.path.join(out_dir, "run_log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "standard", "kind", "rf_power_dBm", "lo_offset_power_dBm", "harmonic",
                        "start_Hz", "stop_Hz", "points", "shared_lo", "sensitivity_V", "flagged", "file"])
        for r in records:
            w.writerow([started.isoformat(timespec="seconds"), a.standard, r["kind"], r["rf_power_dBm"],
                        c["lo_offset_power_dbm"], h, c["start_hz"], c["stop_hz"], c["points"],
                        c["shared_lo"], r.get("sensitivity_V"), r["flagged"], os.path.basename(r["csv"])])
    print("appended", log)
    play(DONE_TUNE, BEEP)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        play(FAIL_TUNE, BEEP)
        sys.exit("aborted (any points already taken were saved as *_partial.csv)")
    except Exception:
        play(FAIL_TUNE, BEEP)   # e.g. instrument error mid-run
        raise
