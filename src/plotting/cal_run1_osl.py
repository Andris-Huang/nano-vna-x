"""One-port OSL calibration of a power-outer run from s11_run.py (shared-LO setup,
11/04/2026, run1).

Shared LO means no k*36-deg phase jumps, so every sweep's complex reading X + jY is
used directly: a plain 3-term error model solved per frequency, separately at each
RF power (the uncalibrated response changes with power, see analysis_run1_power.py).
Ideal standards: open +1, short -1, load 0. The readings are conjugated first
(LO+offset above RF flips the IF phase), see load_complex.

    m = e00 + t*G / (1 - e11*G)   ->   G = (m - e00) / (t + e11*(m - e00))

Outputs in the run folder:
    dut_s11_calibrated_rf<P>dBm.csv  freq, |S11| (lin, dB), phase (deg), Re, Im, error terms
    dut_s11_calibrated.png           |S11| dB and phase vs frequency, all powers
    dut_s11_smith.png                Smith chart, all powers
    osl_error_terms.png              directivity e00, source match e11, tracking t

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_run1_osl.py
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe cal_run1_osl.py data/11042026/run1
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
from cal_osl import error_terms, gamma

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STANDARDS = ("short", "open", "load", "dut")


def load_complex(run_dir):
    """{standard: {power: (f, z)}} with unlocked points as NaN."""
    out = {}
    for s in STANDARDS:
        out[s] = {}
        for p, (path, rows) in load_powers(run_dir, s).items():
            f = np.array([r["freq_Hz"] for r in rows])
            # LO+offset is ABOVE the RF (f + offset), so both IFs are (f+offset) - f and the
            # lock-in phase is phi_LO - phi_signal: the reading is the complex CONJUGATE
            # of the physical reflection. Conjugate here so G and the error terms follow
            # the usual e^{+jwt} convention (phase of a delay decreases with frequency).
            z = np.array([r["X_V"] - 1j * r["Y_V"] for r in rows], complex)
            z[np.array(["ref_" in r["flags"] for r in rows])] = np.nan
            out[s][p] = (f, z)
    return out


def unwrap_nan(ph_deg):
    ok = np.isfinite(ph_deg)
    out = np.full_like(ph_deg, np.nan)
    out[ok] = np.degrees(np.unwrap(np.radians(ph_deg[ok])))
    return out


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1")):
    data = load_complex(run_dir)
    powers = sorted(set.intersection(*(set(data[s]) for s in STANDARDS)))
    if not powers:
        sys.exit("no RF power has all of short/open/load/dut")
    res = {}
    for p in powers:
        f = data["dut"][p][0]
        for s in STANDARDS:
            if not np.allclose(data[s][p][0], f, atol=1):
                sys.exit(f"{s} at {p:+g} dBm has different frequencies")
        ms, mo, ml, md = (data[s][p][1] for s in STANDARDS)
        e00, e11, t = error_terms(ms, mo, ml)
        g = gamma(md, e00, e11, t)
        res[p] = dict(f=f, g=g, e00=e00, e11=e11, t=t)

        path = os.path.join(run_dir, f"dut_s11_calibrated_rf{p:+g}dBm.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["freq_Hz", "S11_mag", "S11_dB", "S11_phase_deg", "S11_re", "S11_im",
                        "e00_re", "e00_im", "e11_re", "e11_im", "t_re", "t_im"])
            for k in range(len(f)):
                w.writerow([f[k], abs(g[k]), 20 * np.log10(abs(g[k])), np.degrees(np.angle(g[k])),
                            g[k].real, g[k].imag, e00[k].real, e00[k].imag, e11[k].real, e11[k].imag,
                            t[k].real, t[k].imag])

    # ---- report -------------------------------------------------------------
    f = res[powers[0]]["f"]
    g_all = np.array([res[p]["g"] for p in powers])
    print(f"OSL per power, {len(f)} points {f[0]/1e9:g}-{f[-1]/1e9:g} GHz, powers {powers} dBm")
    print(f"\n{'RF':>5} {'|S11| dB min/med/max':>22} {'|G|>1 pts':>9} {'phase@1GHz':>10} "
          f"{'|e00| dB med':>12} {'|e11| dB med':>12} {'|t| dB med':>10}")
    for p in powers:
        r = res[p]
        db = 20 * np.log10(np.abs(r["g"]))
        print(f"{p:+5g} {np.nanmin(db):7.2f} {np.nanmedian(db):6.2f} {np.nanmax(db):6.2f} "
              f"{np.sum(np.abs(r['g']) > 1):9d} {np.degrees(np.angle(r['g'][0])):+10.1f} "
              f"{np.nanmedian(20*np.log10(np.abs(r['e00']))):12.1f} "
              f"{np.nanmedian(20*np.log10(np.abs(r['e11']))):12.1f} "
              f"{np.nanmedian(20*np.log10(np.abs(r['t']))):10.1f}")
    # consistency across powers (a linear passive DUT should not depend on power)
    g_mean = np.nanmean(g_all, axis=0)
    print("\nspread across powers (vs the mean over powers):")
    for i, p in enumerate(powers):
        d = np.abs(g_all[i] - g_mean)
        d_db = 20 * np.log10(np.abs(g_all[i]) / np.abs(g_mean))
        d_ph = np.degrees(np.angle(g_all[i] / g_mean))
        print(f"  {p:+5g} dBm: |dG| median {np.nanmedian(d):.3f} max {np.nanmax(d):.3f}; "
              f"mag {np.nanmedian(np.abs(d_db)):.2f} dB median; phase {np.nanmedian(np.abs(d_ph)):.1f} deg median")
    # table at round frequencies
    print("\nDe-embedded DUT S11 (|S11| dB / phase deg):")
    fr = np.arange(1.0e9, 2.0e9 + 1, 0.1e9)
    hdr = "  f (GHz) " + "".join(f"   RF {p:+g} dBm     " for p in powers)
    print(hdr)
    for fx in fr:
        k = int(np.argmin(np.abs(f - fx)))
        print(f"  {f[k]/1e9:7.2f}  " + "".join(
            f"  {20*np.log10(abs(res[p]['g'][k])):7.2f} / {np.degrees(np.angle(res[p]['g'][k])):+7.1f}"
            for p in powers))

    # ---- plots --------------------------------------------------------------
    cmap = plt.get_cmap("viridis")
    col = {p: cmap(i / max(1, len(powers) - 1)) for i, p in enumerate(powers)}
    g_ghz = f / 1e9

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 11))
    for p in powers:
        gg = res[p]["g"]
        ax[0].plot(g_ghz, 20 * np.log10(np.abs(gg)), color=col[p], lw=1.3, label=f"RF {p:+g} dBm")
        ax[1].plot(g_ghz, np.degrees(np.angle(gg)), ".", color=col[p], ms=3, label=f"RF {p:+g} dBm")
        ax[2].plot(g_ghz, unwrap_nan(np.degrees(np.angle(gg))), color=col[p], lw=1.3, label=f"RF {p:+g} dBm")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("|S11| (dB)")
    ax[0].set_title(f"DUT S11, OSL-calibrated per RF power ({os.path.basename(run_dir)})")
    ax[1].set_ylabel("Phase (deg, wrapped)")
    ax[1].set_ylim(-180, 180); ax[1].set_yticks(range(-180, 181, 45))
    ax[2].set_ylabel("Phase (deg, unwrapped)")
    ax[2].set_xlabel("Frequency (GHz)")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "dut_s11_calibrated.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 8))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="k", lw=1)
    for rr in (0.2, 0.5, 1, 2, 5):   # constant-resistance circles
        c, rad = rr / (1 + rr), 1 / (1 + rr)
        ax.plot(c + rad * np.cos(th), rad * np.sin(th), color="0.85", lw=0.7)
    for xx in (0.2, 0.5, 1, 2, 5):   # constant-reactance arcs (clipped to the unit circle)
        for sgn in (1, -1):
            c, rad = 1 + 1j * sgn / xx, 1 / xx
            zc = c + rad * np.exp(1j * th)
            zc = zc[np.abs(zc) <= 1.0001]
            ax.plot(zc.real, zc.imag, ".", color="0.85", ms=0.6)
    ax.axhline(0, color="0.85", lw=0.7)
    for p in powers:
        gg = res[p]["g"]
        ax.plot(gg.real, gg.imag, "-", color=col[p], lw=1.1, label=f"RF {p:+g} dBm")
        ax.plot(gg.real[0], gg.imag[0], "o", color=col[p], ms=5)
        ax.plot(gg.real[-1], gg.imag[-1], "s", color=col[p], ms=5)
    ax.set_aspect("equal"); ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    ax.set_title("DUT S11 (o = 1 GHz, square = 2 GHz)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "dut_s11_smith.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 10))
    for p in powers:
        r = res[p]
        ax[0].plot(g_ghz, 20 * np.log10(np.abs(r["e00"])), color=col[p], lw=1.2, label=f"RF {p:+g} dBm")
        ax[1].plot(g_ghz, 20 * np.log10(np.abs(r["e11"])), color=col[p], lw=1.2, label=f"RF {p:+g} dBm")
        ax[2].plot(g_ghz, 20 * np.log10(np.abs(r["t"])), color=col[p], lw=1.2, label=f"RF {p:+g} dBm")
    ax[0].set_ylabel("|e00| directivity (dBV)")
    ax[1].set_ylabel("|e11| source match (dB)")
    ax[2].set_ylabel("|e01 e10| tracking (dBV)")
    ax[2].set_xlabel("Frequency (GHz)")
    ax[0].set_title("OSL error terms per RF power")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "osl_error_terms.png"), dpi=120)
    plt.close(fig)
    print(f"\nsaved dut_s11_calibrated_rf*.csv, dut_s11_calibrated.png, dut_s11_smith.png, "
          f"osl_error_terms.png in {run_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
