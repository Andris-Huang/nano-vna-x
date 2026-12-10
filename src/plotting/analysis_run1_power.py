"""Compare the RF-power sweeps of one standard in a run folder (power-outer runs from
s11_run.py, 11/04/2026): amplitude and phase vs frequency at each power, and the
complex ratio to the highest power (compression / AM-PM, range-change steps).

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_run1_power.py short
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_run1_power.py open data/11042026/run1
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_phase_deembed import unwrap_gaps
from heterodyne import load_sweep

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_powers(run_dir, standard):
    out = {}
    for path in sorted(glob.glob(os.path.join(run_dir, f"s11_{standard}_freqsweep_*dBm_[0-9]*.csv"))):
        if "_partial" in path:
            continue
        p = float(re.search(r"_rf([+-][0-9.]+)dBm_", path).group(1))
        out[p] = (path, load_sweep(path))  # a later file at the same power replaces an earlier one
    return dict(sorted(out.items()))


def main(standard="short", run_dir=os.path.join(HERE, "data", "11042026", "run1")):
    data = load_powers(run_dir, standard)
    if not data:
        sys.exit(f"no {standard} sweeps in {run_dir}")
    powers = list(data)
    p_ref = powers[-1]
    f = np.array([r["freq_Hz"] for r in data[p_ref][1]])
    g = f / 1e9
    z, sens, flags = {}, {}, {}
    for p, (path, rows) in data.items():
        zz = np.array([r["X_V"] + 1j * r["Y_V"] for r in rows], complex)
        bad = np.array(["ref_" in r["flags"] for r in rows])
        zz[bad] = np.nan
        z[p] = zz
        sens[p] = np.array([r.get("sens_V", np.nan) if r.get("sens_V", "") != "" else np.nan for r in rows], float)
        flags[p] = sum(bool(r["flags"]) for r in rows)

    print(f"{standard}: {len(powers)} powers {powers} dBm, {len(f)} points, {g[0]:g}-{g[-1]:g} GHz")
    print(f"{'RF':>6} {'range':>9} {'flag':>4} {'R min..max (dBV)':>18} {'ripple p-p':>10} "
          f"{'delay':>8} {'phase-lin rms':>13} {'peak/FS':>7}")
    unw, fits = {}, {}
    for p in powers:
        amp = 20 * np.log10(np.abs(z[p]))
        u, _ = unwrap_gaps(f, np.degrees(np.angle(z[p])))
        ok = np.isfinite(u)
        fit = np.polyfit(f[ok], u[ok], 1)
        unw[p], fits[p] = u, fit
        res = u - np.polyval(fit, f)
        rng = sorted({x for x in sens[p] if np.isfinite(x)})
        peak = np.nanmax(np.abs(z[p]) / sens[p]) if rng else np.nan
        print(f"{p:+6g} {','.join(f'{x*1e3:g}' for x in rng):>7}mV {flags[p]:4d} "
              f"{np.nanmin(amp):8.2f}..{np.nanmax(amp):6.2f}   {np.nanmax(amp)-np.nanmin(amp):7.2f} dB "
              f"{-fit[0]/360*1e9:+7.2f}ns {np.nanstd(res):10.1f} deg {peak*100:6.0f}%")

    # complex ratio to the highest power: a linear system gives a constant (flat) ratio
    print(f"\nratio to RF {p_ref:+g} dBm (flat = same shape; mean = IF gain difference):")
    print(f"{'RF':>6} {'mean dB':>8} {'expect':>7} {'std dB':>7} {'p-p dB':>7} {'mean deg':>9} {'std deg':>8} {'p-p deg':>8}")
    ratio = {}
    for p in powers:
        r = z[p] / z[p_ref]
        ratio[p] = r
        d_db = 20 * np.log10(np.abs(r))
        d_ph = np.degrees(np.angle(r * np.exp(-1j * np.angle(np.nanmean(r)))))  # centred on the mean
        m_ph = np.degrees(np.angle(np.nanmean(r)))
        print(f"{p:+6g} {np.nanmean(d_db):+8.2f} {p - p_ref:+7.0f} {np.nanstd(d_db):7.3f} "
              f"{np.nanmax(d_db)-np.nanmin(d_db):7.3f} {m_ph:+9.2f} {np.nanstd(d_ph):8.2f} "
              f"{np.nanmax(d_ph)-np.nanmin(d_ph):8.2f}")
    steps = [(a, b) for a, b in zip(powers[:-1], powers[1:])]
    print("\nIF gain per RF step (median over frequency):")
    for a, b in steps:
        d = 20 * np.log10(np.abs(z[b] / z[a]))
        ra, rb = np.nanmedian(sens[a]), np.nanmedian(sens[b])
        tag = f"  (range {ra*1e3:g} -> {rb*1e3:g} mV)" if ra != rb else ""
        print(f"  {a:+g} -> {b:+g} dBm (+{b-a:g} dB RF): IF {np.nanmedian(d):+.2f} dB "
              f"(spread over freq {np.nanpercentile(d, 5):+.2f}..{np.nanpercentile(d, 95):+.2f}){tag}")

    cmap = plt.get_cmap("viridis")
    col = {p: cmap(i / max(1, len(powers) - 1)) for i, p in enumerate(powers)}
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 14))
    common = fits[p_ref]
    for p in powers:
        lab = f"RF {p:+g} dBm ({np.nanmedian(sens[p])*1e3:g} mV FS)"
        ax[0].plot(g, 20 * np.log10(np.abs(z[p])), color=col[p], lw=1.2, label=lab)
        res = unw[p] - np.polyval(common, f)
        res -= np.nanmean(res)
        ax[1].plot(g, res, color=col[p], lw=1.2, label=lab)
        if p != p_ref:
            ax[2].plot(g, 20 * np.log10(np.abs(ratio[p])) - (p - p_ref), color=col[p], lw=1.2,
                       label=f"{p:+g} dBm: |ratio| - ({p - p_ref:+g} dB)")
            d_ph = np.degrees(np.angle(ratio[p] * np.exp(-1j * np.angle(np.nanmean(ratio[p])))))
            ax[3].plot(g, d_ph, color=col[p], lw=1.2, label=f"{p:+g} dBm")
    ax[0].set_ylabel("Amplitude R (dBV)")
    ax[0].set_title(f"{standard}: RF power sweep (uncalibrated), {os.path.basename(run_dir)}")
    ax[1].set_ylabel(f"Unwrapped phase - linear fit\nof {p_ref:+g} dBm (deg)")
    ax[2].set_ylabel(f"|z / z({p_ref:+g})| minus RF\ndifference (dB)")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_title("0 dB = IF scales 1:1 with RF; > 0 = higher power is compressed")
    ax[3].set_ylabel(f"phase(z / z({p_ref:+g})) about\nits mean (deg)")
    ax[3].set_xlabel("Frequency (GHz)")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out = os.path.join(run_dir, f"{standard}_power_comparison.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("\nsaved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
