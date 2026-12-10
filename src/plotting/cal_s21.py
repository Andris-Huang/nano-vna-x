"""S21 thru-response calibration of a power-outer run from s11_run.py, with the
wiring changed by hand for transmission: s11_thru_* and s11_dut_* in one run folder.

Per RF power and frequency (readings conjugated first, see cal_run1_osl.py):
    S21 = m_dut / m_thru

What it corrects: tracking (cable/mixer loss and delay of the whole path, frequency
response). What it does NOT correct: leakage that bypasses the DUT, and source/load mismatch (needs a full two-port cal, which this one-receiver
setup cannot do), so mismatch ripple between the DUT and the test ports stays in.
The thru is taken as ideal and zero-length (flush): if it is an adapter or cable, its
loss and delay are removed from the DUT result too.

Outputs in the run folder: dut_s21_calibrated_rf<P>dBm.csv, dut_s21_calibrated.png
(|S21| dB, phase, group delay per power).

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_s21.py data/11042026/run2
    # run1 naming: 10 dB thru = s21_10dB, DUT in the S21 wiring = s21_dut:
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_s21.py data/11042026/run1 --thru-label s21_10dB --dut-label s21_dut
    # thru taken from another folder / under another label (e.g. the renamed 10 dB thru):
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_s21.py data/11042026/run2 --thru-dir data/11042026/run1 --thru-label s21_10dB
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(run_dir, standard):
    out = {}
    for p, (path, rows) in load_powers(run_dir, standard).items():
        f = np.array([r["freq_Hz"] for r in rows])
        z = np.array([r["X_V"] - 1j * r["Y_V"] for r in rows], complex)  # conjugate: LO+offset above RF
        z[np.array(["ref_" in r["flags"] for r in rows])] = np.nan
        out[p] = (f, z)
    return out


def main(run_dir=os.path.join(HERE, "data", "11042026", "run2"), thru_dir=None, thru_label="thru",
         dut_label="dut"):
    thru_dir = thru_dir or run_dir
    out_name = dut_label if "s21" in dut_label else f"{dut_label}_s21"   # s21_dut -> s21_dut_calibrated*
    thru, dut = load(thru_dir, thru_label), load(run_dir, dut_label)
    powers = sorted(set(thru) & set(dut))
    if not powers:
        sys.exit(f"need s11_{thru_label}_* in {thru_dir} and s11_{dut_label}_* in {run_dir} at the same RF power "
                 f"(thru powers {sorted(thru)}, dut powers {sorted(dut)})")
    print(f"S21 thru-response cal, powers {powers} dBm; thru = s11_{thru_label}_* in {thru_dir}, "
          f"dut = s11_{dut_label}_* in {run_dir}")
    res = {}
    for p in powers:
        f, mt = thru[p]
        fd, md = dut[p]
        if not np.allclose(f, fd, atol=1):
            sys.exit(f"thru and dut frequencies differ at {p:+g} dBm")
        s21 = md / mt
        ph = np.full(len(f), np.nan)
        ok = np.isfinite(s21)
        ph[ok] = np.degrees(np.unwrap(np.angle(s21[ok])))
        gd = np.full(len(f), np.nan)
        gd[ok] = -np.gradient(ph[ok], f[ok]) / 360.0          # group delay (s)
        res[p] = dict(f=f, s21=s21, ph=ph, gd=gd)
        with open(os.path.join(run_dir, f"{out_name}_calibrated_rf{p:+g}dBm.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["freq_Hz", "S21_mag", "S21_dB", "S21_phase_deg", "S21_phase_unwrapped_deg",
                        "group_delay_ns", "S21_re", "S21_im"])
            for k in range(len(f)):
                w.writerow([f[k], abs(s21[k]), 20 * np.log10(abs(s21[k])), np.degrees(np.angle(s21[k])),
                            ph[k], gd[k] * 1e9, s21[k].real, s21[k].imag])
        db = 20 * np.log10(np.abs(s21))
        print(f"  RF {p:+5g} dBm: |S21| {np.nanmin(db):6.2f} .. {np.nanmax(db):6.2f} dB (median {np.nanmedian(db):6.2f}), "
              f"group delay median {np.nanmedian(gd)*1e9:+.3f} ns")

    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 10))
    for i, p in enumerate(powers):
        c = cmap(i / max(1, len(powers) - 1))
        g = res[p]["f"] / 1e9
        ax[0].plot(g, 20 * np.log10(np.abs(res[p]["s21"])), color=c, lw=1.3, label=f"RF {p:+g} dBm")
        ax[1].plot(g, res[p]["ph"], color=c, lw=1.3, label=f"RF {p:+g} dBm")
        ax[2].plot(g, res[p]["gd"] * 1e9, color=c, lw=1.0, label=f"RF {p:+g} dBm")
    ax[0].set_ylabel("|S21| (dB)")
    ax[0].set_title(f"DUT S21 ({dut_label}, {os.path.basename(run_dir)}) / thru ({thru_label}, "
                    f"{os.path.basename(os.path.normpath(thru_dir))})")
    ax[1].set_ylabel("Phase (deg, unwrapped)")
    ax[2].set_ylabel("Group delay (ns)")
    ax[2].set_xlabel("Frequency (GHz)")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(run_dir, f"{out_name}_calibrated.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out, f"and {out_name}_calibrated_rf*.csv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="S21 thru-response calibration")
    ap.add_argument("run_dir", help="folder with the s11_<dut-label>_* DUT sweeps (outputs go here)")
    ap.add_argument("--thru-dir", help="folder with the thru sweeps (default: run_dir)")
    ap.add_argument("--thru-label", default="thru", help="standard name of the thru files (default: thru)")
    ap.add_argument("--dut-label", default="dut", help="standard name of the DUT files (default: dut)")
    a = ap.parse_args()
    main(a.run_dir, a.thru_dir, a.thru_label, a.dut_label)
