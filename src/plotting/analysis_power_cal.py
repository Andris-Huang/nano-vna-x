"""Absolute power calibration of the DUT measurements (run1, 11/04/2026).

Measured: RF set +17 dBm -> +11.5 dBm at the DUT input line (before the 10 dB pad),
so the source-to-line loss is LINE_LOSS_DB = 5.5 dB, assumed constant over power and
frequency. Chain now: line -> 10 dB pad -> DUT -> 10 dB pad -> mixer -> lock-in.

The thru reference s21_20dB contains the same 20 dB of pads, so
    dut / thru  =  P_out(DUT output plane) - P_in(DUT input plane)        [dB]
for any split of the pads before/after the DUT, and P_out = P_in + S21.

Runs:
    fundamental  s21_dut    (20:02)  no pad before the DUT (added ~20:15): P_in = P_RF - 5.5
    n = 2        s21_dut_h2 (20:43)  10 dB before the DUT:                 P_in = P_RF - 15.5
Mixer drive in the thru sets: P_mix = P_RF - 5.5 - attenuation.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_power_cal.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analysis_s21_h2_vs_h1 as h2cal
from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINE_LOSS_DB = 17.0 - 11.5
PRE_PAD_FUND, PRE_PAD_H2, POST_PAD = 0.0, 10.0, 10.0
MIXER_P1DB_REL = 6.2      # median 1 dB compression of the thru mixer curve, in (RF setting - attenuation)


def zload(run_dir, std):
    return {p: (np.array([r["freq_Hz"] for r in rows]),
                np.array([r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows]))
            for p, (path, rows) in load_powers(run_dir, std).items()}


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1")):
    D, T = zload(run_dir, "s21_dut"), zload(run_dir, "s21_20dB")
    powers = sorted(set(D) & set(T))
    print(f"line loss {LINE_LOSS_DB:.1f} dB (RF +17 dBm -> +11.5 dBm at the DUT line)")
    print(f"mixer: thru-curve P1dB at relative drive {MIXER_P1DB_REL:+.1f} dB -> {MIXER_P1DB_REL - LINE_LOSS_DB:+.1f} dBm at the "
          f"mixer input (median over 1-2 GHz); linear (< 0.1 dB) below about {-2 - LINE_LOSS_DB:+.1f} dBm")
    print("\nFUNDAMENTAL (s21_dut / s21_20dB, no pad before the DUT):")
    print(f"{'RF set':>7} {'P_in DUT':>9} {'gain med':>9} {'P_out med':>10} {'P_out 10-90%':>14} {'mixer in':>9}")
    pin_f, pout_f, gain_f, spread = [], [], [], []
    for p in powers:
        f, zd = D[p]
        s = zd / T[p][1]
        g = 20 * np.log10(np.abs(s))
        pin = p - LINE_LOSS_DB - PRE_PAD_FUND
        pout = pin + g
        pmix = np.nanmedian(pout) - POST_PAD - (20 - POST_PAD - PRE_PAD_FUND)  # all 20 dB after the DUT in this run
        pin_f.append(pin); pout_f.append(np.nanmedian(pout)); gain_f.append(np.nanmedian(g))
        spread.append(np.nanpercentile(pout, [10, 90]))
        print(f"{p:+7g} {pin:+8.1f}  {np.nanmedian(g):+8.2f}  {np.nanmedian(pout):+9.2f}  "
              f"{np.nanpercentile(pout, 10):+6.1f}..{np.nanpercentile(pout, 90):+5.1f}  {pmix:+8.1f}")
    pin_f, pout_f, gain_f = map(np.array, (pin_f, pout_f, gain_f))
    g0 = gain_f[0]
    for k in range(1, len(pin_f)):
        print(f"   gain change at P_in {pin_f[k]:+.1f} dBm vs {pin_f[0]:+.1f} dBm: {gain_f[k]-g0:+.2f} dB")

    print("\nn = 2 (s21_dut_h2 referred to the fundamental thru; 10 dB pad before the DUT):")
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        res, f2 = h2cal.main(run_dir)
    print(f"{'RF set':>7} {'P_in DUT':>9} {'P_2f out med':>13} {'P_fund out (interp)':>20} {'2f rel. fund.':>14} {'fund. at mixer':>15}")
    rows = []
    for p, r in res.items():
        pin = p - LINE_LOSS_DB - PRE_PAD_H2
        p2f = pin + 20 * np.log10(np.abs(r["s"]))
        pfund = np.interp(pin, pin_f, pout_f)
        rows.append((pin, np.nanmedian(p2f), pfund))
        print(f"{p:+7g} {pin:+8.1f}  {np.nanmedian(p2f):+11.1f} dBm  {pfund:+14.1f} dBm   {np.nanmedian(p2f)-pfund:+9.1f} dBc  "
              f"{pfund - POST_PAD:+10.1f} dBm")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    a = ax[0]
    xs = np.linspace(pin_f[0] - 2, pin_f[-1] + 1, 10)
    a.plot(xs, xs + g0, ":", color="0.4", label=f"linear, gain {g0:+.1f} dB (at {pin_f[0]:+.1f} dBm, lower bound)")
    sp = np.array(spread)
    a.fill_between(pin_f, sp[:, 0], sp[:, 1], color="tab:blue", alpha=0.15, label="fundamental P_out, 10-90 % over 1-2 GHz")
    a.plot(pin_f, pout_f, "o-", color="tab:blue", label="fundamental P_out (median)")
    r2 = np.array(rows)
    a.plot(r2[:, 0], r2[:, 1], "s-", color="tab:purple", label="2f output (median, 1-1.5 GHz; n=1/n=2 receiver assumed equal)")
    a.set_xlabel("DUT input power (dBm)")
    a.set_ylabel("DUT output power (dBm)")
    a.set_title("DUT output vs input (absolute, from the 11.5 dBm line measurement)")
    a.legend(fontsize=8, loc="center right")
    a.grid(True, alpha=0.3)
    a = ax[1]
    a.plot(pin_f, gain_f, "o-", color="tab:blue", label="fundamental gain (median)")
    a.axhline(g0 - 1, color="tab:orange", ls="--", lw=1, label=f"1 dB below the {pin_f[0]:+.1f} dBm gain")
    a.set_xlabel("DUT input power (dBm)")
    a.set_ylabel("Gain (dB)")
    a.set_title("Fundamental gain compression (includes some mixer compression at the top)")
    a.legend(fontsize=8)
    a.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(run_dir, "dut_power_calibrated.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("\nsaved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
