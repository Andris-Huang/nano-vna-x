"""One calibration-standard sweep at the calibration settings, with the 36-deg
phase jumps de-embedded (see analysis_phase_deembed.py).

Calibration settings (11/04/2026): offset 25 kHz, 1-2 GHz, 201 points (5 MHz step,
which the de-embedding assumes), RF -20 dBm, LO +10 dBm, LO+offset +10 dBm.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_run.py open
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_run.py short --points 201
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analysis_phase_deembed as ap
from analysis_phase_deembed import unwrap_gaps  # moved there 12/08
from heterodyne import DATA_DIR, HeterodyneSetup

CAL = dict(start=1e9, stop=2e9, points=201, rf_power=-20.0,
           lo_power=10.0, lo_offset_power=10.0, offset_hz=25e3)


def run(label, n_avg=3, shared_lo=False, step_wait_s=None, **over):
    c = {**CAL, **over}
    with HeterodyneSetup(offset_hz=c["offset_hz"], lo_power_dbm=c["lo_power"],
                         lo_offset_power_dbm=c["lo_offset_power"], shared_lo=shared_lo,
                         step_wait_s=step_wait_s) as h:
        lo = "RF split (shared)" if shared_lo else f"{h.lo.get_power():+.1f} dBm"
        print(f"LO {lo}, LO+offset {h.lo_offset.get_power():+.1f} dBm, "
              f"offset {h.offset_hz/1e3:g} kHz, TC {h.tc_s*1e3:g} ms, sens {h.sensitivity_V:g} V, "
              f"min wait after step {h.min_step_wait_s*1e3:.0f} ms")
        f, rows = h.frequency_sweep(c["start"], c["stop"], c["points"], c["rf_power"],
                                    n_avg=n_avg, label=label, plot=False)
    return f, rows


def plot(f, rows, label, png, jumps=True):
    """jumps=True: separate-LO data with random k*36-deg jumps (de-embedded).
    jumps=False: shared-LO data, no jumps (plain unwrap)."""
    bad = np.array(["ref_" in r["flags"] for r in rows])
    amp = np.array([r["R_dBV"] for r in rows], float); amp[bad] = np.nan
    ph = np.array([r["phase_deg"] for r in rows], float); ph[bad] = np.nan
    step = f[1] - f[0]
    if not jumps:
        u, slope = unwrap_gaps(f, ph)
        d = (np.diff(ph) + 180) % 360 - 180
        print(f"phase slope {np.nanmedian(slope):+.1f} deg/step (local {np.nanmin(slope):+.1f}..{np.nanmax(slope):+.1f}); "
              f"single-step change std {np.nanstd(d):.1f} deg")
    elif abs(step - ap.STEP_HZ) > 1:
        raise ValueError(f"de-embedding assumes a {ap.STEP_HZ/1e6:g} MHz step, sweep has {step/1e6:g} MHz")
    if jumps:
        u, slope, resid = ap.deembed_local(f, ph)
        print(f"local slope {np.nanmin(slope):+.1f}..{np.nanmax(slope):+.1f} deg/step; "
              f"step residual std {np.nanstd(resid):.1f} deg, {np.sum(np.abs(resid) > 12)} steps > 12 deg")
    ok = ~np.isnan(u)
    fit = np.polyfit(f[ok], u[ok], 1)
    tau_ns = -fit[0] / 360 * 1e9
    res = u - np.polyval(fit, f)

    g = f / 1e9
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 14),
                           gridspec_kw={"height_ratios": [0.8, 1.4, 1, 0.8]})
    ax[0].plot(g, amp, color="tab:blue", lw=1.2)
    ax[0].set_ylabel("Amplitude R (dBV)")
    ref = np.nanmedian([r["ref_Hz"] for r in rows])
    ax[0].set_title(f"{label}: uncalibrated, RF {rows[0]['rf_power_dBm']:+g} dBm, "
                    f"offset {ref/1e3:.0f} kHz")
    if jumps:
        cand = (ph[:, None] + ap.Q * np.arange(10)[None, :] + 180) % 360 - 180
        ax[1].plot(np.repeat(g[:, None], 10, axis=1), cand, ".", color="0.75", ms=2.5)
        ax[1].plot([], [], ".", color="0.75", label="all 10 candidates (measured + k x 36 deg)")
        ax[1].plot(g, (u + 180) % 360 - 180, ".", color="tab:blue", ms=4, label="chosen (de-embedded, wrapped)")
    ax[1].plot(g, ph, "o", color="tab:red", ms=2.5, label="measured")
    ax[1].set_ylim(-180, 180)
    ax[1].set_yticks(range(-180, 181, 36 if jumps else 45))
    ax[1].set_ylabel("Phase (deg)")
    ax[1].legend(fontsize=8, loc="upper right", ncol=3)
    ax[2].plot(g, u, color="tab:blue", lw=1.3,
               label="de-embedded (36-deg jumps removed)" if jumps else "unwrapped (no jumps; gaps bridged by local slope)")
    ax[2].plot(g, np.polyval(fit, f), ":", color="k",
               label=f"linear fit: {tau_ns:+.1f} ns" + (" (+ n x 20 ns)" if jumps else ""))
    ax[2].set_ylabel("Corrected phase (deg)" if jumps else "Unwrapped phase (deg)")
    ax[2].legend(fontsize=8)
    ax[3].plot(g, res, color="tab:purple", lw=1.2)
    ax[3].set_ylabel("Corrected - linear (deg)")
    ax[3].set_xlabel("Frequency (GHz)")
    for a in ax:
        a.grid(True, alpha=0.3)
        for xv in g[bad]:
            a.axvline(xv, color="red", alpha=0.2, lw=2)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)
    print(f"delay {tau_ns:+.2f} ns" + (" (mod 20 ns)" if jumps else "") + f"; residual p-p {np.nanmax(res)-np.nanmin(res):.1f} deg, "
          f"rms {np.nanstd(res):.1f} deg; amplitude {np.nanmin(amp):.1f}..{np.nanmax(amp):.1f} dBV; "
          f"{bad.sum()} unlocked points")
    print("saved", png)


def replot(csv_path, jumps=True):
    from heterodyne import load_sweep
    rows = load_sweep(csv_path)
    label = os.path.basename(csv_path)[4:].split("_freqsweep")[0]
    plot(np.array([r["freq_Hz"] for r in rows]), rows, label,
         csv_path[:-4] + ("_deembed.png" if jumps else "_phase.png"), jumps=jumps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", help="standard connected: open / short / load / thru / dut")
    p.add_argument("--points", type=int, default=CAL["points"])
    p.add_argument("--n-avg", type=int, default=3)
    p.add_argument("--offset", type=float, default=CAL["offset_hz"], help="LO offset in Hz")
    p.add_argument("--rf-power", type=float, default=CAL["rf_power"], help="RF output (dBm)")
    p.add_argument("--step-wait", type=float, default=None,
                   help="minimum time (s) from frequency step to first reading")
    p.add_argument("--shared-lo", action="store_true",
                   help="RF generator is split and also used as the LO (LO generator not used)")
    a = p.parse_args()
    f, rows = run(a.label, a.n_avg, shared_lo=a.shared_lo, step_wait_s=a.step_wait,
                  points=a.points, offset_hz=a.offset,
                  rf_power=a.rf_power)
    newest = sorted(x for x in os.listdir(DATA_DIR) if x.startswith(f"s11_{a.label}_") and x.endswith(".csv"))[-1]
    plot(f, rows, a.label, os.path.join(DATA_DIR, newest[:-4] + ("_phase.png" if a.shared_lo else "_deembed.png")),
         jumps=not a.shared_lo)
