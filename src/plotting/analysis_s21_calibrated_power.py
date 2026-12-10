"""DUT S21 at the fundamental and the 2nd harmonic on the calibrated power scale
(run1, 11/04/2026). Uses the constants of analysis_power_cal.py.
    fundamental (s21_dut / s21_20dB): P_in = P_RF - 5.5 dBm, P_out = P_in + S21
    2nd harmonic, RAW definition (user, 11/04): no thru calibration;
        P_2f = lock-in R (dBV, rms) converted to dBm in 50 ohm (+13.01 dB)
        S21_2f = (P_2f + 10 dB output pad) - (P_RF - 15.5 dBm)   [DUT output plane vs DUT input]
        applied identically at every RF power.
25 MHz complex average. The n=2 reading is affected by mixer saturation from the DUT
fundamental (+7..+9 dBm at the mixer).

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_s21_calibrated_power.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analysis_s21_h2_vs_h1 as h2cal
from analysis_power_cal import LINE_LOSS_DB, POST_PAD, PRE_PAD_FUND, PRE_PAD_H2, zload
from analysis_s21_h2 import cavg

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DBV_TO_DBM_50 = 10 * np.log10(1 / 50 * 1000)    # 0 dBV rms into 50 ohm = +13.01 dBm
SA_H2_DBM, SA_FUND_DBM = -48.0, 0.5   # spectrum analyser: sig gen 2f at the DUT input when the fundamental there is +0.5 dBm
SOURCE_H2_SLOPE = 2.0                 # dB of source 2f per dB of fundamental (second order)
SOURCE_H2_GAIN_DB = 0.0               # assumed DUT gain at 2f for the source harmonic (unknown; 0 dB default)


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1")):
    D, T = zload(run_dir, "s21_dut"), zload(run_dir, "s21_20dB")
    fund = {}
    for p in sorted(set(D) & set(T)):
        f, zd = D[p]
        s = zd / T[p][1]
        n = max(3, int(round(25e6 / (f[1] - f[0]))) | 1)
        fund[p - LINE_LOSS_DB - PRE_PAD_FUND] = (f, cavg(s, np.isfinite(s), n))
    # 2nd harmonic, raw: lock-in dBV -> dBm (50 ohm), referred to the DUT input power P_RF - 15.5 dBm
    # Source-harmonic removal from the spectrum-analyser measurement (user, 11/04):
    # sig gen 2nd harmonic = SA_H2_DBM when the fundamental is SA_FUND_DBM at the DUT input
    # (RF +16 dBm - 15.5 dB). Scaled to other RF powers with slope SOURCE_H2_SLOPE (2 = second order),
    # carried to the lock-in like the DUT output: DUT gain at 2f (SOURCE_H2_GAIN_DB), 10 dB output pad,
    # receiver conversion K1 (lock-in dBm - mixer input dBm, from the fundamental thru), then expressed
    # in the same raw frame (minus the DUT input power RF - 15.5 dB) and removed as power (no phase from the SA).
    T20 = zload(run_dir, "s21_20dB")
    K1 = float(np.nanmedian([np.nanmedian(20 * np.log10(np.abs(T20[q][1])) + DBV_TO_DBM_50 - (q - LINE_LOSS_DB - 20))
                             for q in (5.0, 8.0, 11.0) if q in T20]))
    H = zload(run_dir, "s21_dut_h2")
    harm = {}
    src_info = {}
    for p, (f2, z2) in sorted(H.items()):
        n2 = max(3, int(round(25e6 / (f2[1] - f2[0]))) | 1)
        p_ref = p - LINE_LOSS_DB - PRE_PAD_H2          # real DUT input power (after the 10 dB pad)
        za = cavg(z2, np.isfinite(z2), n2)
        x_u = 20 * np.log10(np.abs(za)) + DBV_TO_DBM_50 + POST_PAD - p_ref   # S21_2f (output pad added back) before removal
        p_src_in = SA_H2_DBM + SOURCE_H2_SLOPE * ((p - LINE_LOSS_DB - PRE_PAD_H2) - SA_FUND_DBM)
        def x_src_for(gain_db):
            return p_src_in + gain_db - POST_PAD + K1 + POST_PAD - p_ref    # source 2f, same frame (pad in and back out)
        x_src = x_src_for(SOURCE_H2_GAIN_DB)
        lin = 10 ** (x_u / 10) - 10 ** (x_src / 10)
        x_c = np.where(lin > 0, 10 * np.log10(np.where(lin > 0, lin, 1)), np.nan)
        p_raw = x_c + p_ref - POST_PAD                # lock-in dBm (source removed), before adding the pad back
        harm[p] = (f2, x_c, p_raw, p_ref, za, x_u, x_src)
        lin18 = 10 ** (x_u / 10) - 10 ** (x_src_for(18.0) / 10)
        x_c18 = np.where(lin18 > 0, 10 * np.log10(np.where(lin18 > 0, lin18, 1)), np.nan)
        src_info[p] = (p_src_in, x_src, x_src_for(18.0), np.nanmedian(x_c - x_u), np.nanmedian(x_c18 - x_u),
                       np.nanmin(x_c18 - x_u))

    cf = plt.get_cmap("Blues")
    ch = plt.get_cmap("Purples")
    pf, ph = sorted(fund), sorted(harm)
    colf = {p: cf(0.45 + 0.55 * i / max(1, len(pf) - 1)) for i, p in enumerate(pf)}
    colh = {p: ch(0.5 + 0.5 * i / max(1, len(ph) - 1)) for i, p in enumerate(ph)}
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 15), gridspec_kw={"height_ratios": [1.1, 1.1, 1.1, 0.9]})

    for p in pf:
        f, s = fund[p]
        ax[0].plot(f / 1e9, 20 * np.log10(np.abs(s)), color=colf[p], lw=1.6, label=f"P_in {p:+.1f} dBm")
        ax[2].plot(f / 1e9, p + 20 * np.log10(np.abs(s)), color=colf[p], lw=1.6, label=f"fundamental, P_in {p:+.1f} dBm")
        ax[3].plot(f / 1e9, np.degrees(np.angle(s)), color=colf[p], lw=1.4, label=f"fundamental, P_in {p:+.1f} dBm")
    for p in ph:
        f, s21_2f, p_raw, p_ref, za, s21_u, x_src = harm[p]
        ax[1].plot(f / 1e9, s21_u, color=colh[p], lw=0.9, ls=":", alpha=0.8)
        ax[1].plot(f / 1e9, s21_2f, color=colh[p], lw=1.6,
                   label=f"RF {p:+g} dBm: (P_2f + {POST_PAD:g} dB) - ({p_ref:+.1f} dBm), source 2f removed")
        ax[1].axhline(x_src, color=colh[p], lw=0.8, ls="--")
        ax[1].axhline(src_info[p][2], color=colh[p], lw=0.8, ls="-.")
        ax[3].plot(f / 1e9, np.degrees(np.angle(za)), color=colh[p], lw=1.0, ls="--", label=f"2nd harmonic raw, RF {p:+g} dBm")
    print("S21 (25 MHz average), medians over the plotted band:")
    for p in pf:
        f, s = fund[p]; m = (f >= 1e9) & (f <= 1.5e9)
        print(f"  fundamental  P_in {p:+5.1f} dBm: |S21| {np.nanmedian(20*np.log10(np.abs(s))):+6.2f} dB over 1-2 GHz "
              f"({np.nanmedian(20*np.log10(np.abs(s[m]))):+6.2f} dB over 1-1.5 GHz), P_out {p + np.nanmedian(20*np.log10(np.abs(s))):+6.2f} dBm")
    for p in ph:
        f, s21_2f, p_raw, p_ref, za, s21_u, x_src = harm[p]
        p_src_in, xs0, xs18, d0, d18, d18min = src_info[p]
        print(f"  RF {p:+g} dBm: source 2f at DUT input {p_src_in:+.1f} dBm -> raw-frame level {xs0:+.1f} dB "
              f"(DUT gain at 2f 0 dB) / {xs18:+.1f} dB (if +18 dB); removal changes S21_2f by median {d0:+.3f} dB "
              f"(0 dB case) / {d18:+.2f} dB, worst {d18min:+.1f} dB (+18 dB case)")
        print(f"  2nd harmonic RF {p:+g} dBm: raw P_2f (source removed) median {np.nanmedian(p_raw):+6.2f} dBm "
              f"({np.nanmin(p_raw):+.1f}..{np.nanmax(p_raw):+.1f}), reference DUT input P_RF-{LINE_LOSS_DB + PRE_PAD_H2:g} = {p_ref:+.1f} dBm "
              f"-> S21_2f median {np.nanmedian(s21_2f):+6.2f} dB ({np.nanmin(s21_2f):+.1f}..{np.nanmax(s21_2f):+.1f})")
    print("  S21_2f at selected frequencies (dB):  " + "   ".join(f"RF {p:+g}" for p in ph))
    for fx in (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5):
        row = f"     {fx:.2f} GHz (2f {2*fx:.2f}):"
        for p in ph:
            f, s21_2f = harm[p][0], harm[p][1]
            i = np.argmin(np.abs(f - fx * 1e9))
            row += f"   {s21_2f[i]:+6.1f}" if np.isfinite(s21_2f[i]) else "      n/a"
        print(row)

    ax[0].set_ylabel("|S21| fundamental (dB)")
    ax[0].set_title("Fundamental S21 = P_out(f) - P_in(f)   (s21_dut / s21_20dB)")
    ax[1].set_ylabel("S21 2nd harmonic (dB)")
    ax[1].set_title("2nd-harmonic S21 (raw) = lock-in dBm + 10 dB output pad - DUT input (RF set - 15.5 dB), sig-gen 2f (-48 dBm @ +0.5 dBm, SA) removed;\n"
                    "dotted = before removal; dashed / dash-dot = source 2f level if DUT gain at 2f is 0 / +18 dB")
    ax[2].set_ylabel("DUT output power (dBm)")
    ax[2].set_title("Absolute fundamental output of the DUT (P_in + S21)")
    ax[3].set_ylabel("Phase (deg, wrapped)")
    ax[3].set_ylim(-180, 180); ax[3].set_yticks(range(-180, 181, 90))
    ax[3].set_xlabel("Fundamental (input) frequency f (GHz); harmonic at 2f")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout()
    out = os.path.join(run_dir, "dut_s21_fund_h2_calibrated_power.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
