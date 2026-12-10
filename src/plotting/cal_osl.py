"""One-port OSL calibration of the heterodyne data with the k*36-deg phase jumps
removed (11/04/2026).

Steps
 1. Subtract the RF-off background (LO leakage). The leakage has a smooth phase
    with no jumps, so it has to come off before any phase de-embedding.
 2. Work with each sweep's phase *relative to the short*. Rotating every
    measurement by the same angle leaves Gamma unchanged, so the short's own
    absolute phase and delay drop out. Open and DUT share the short's path, so
    their relative phase changes slowly and is easy to unwrap through the jumps
    (deembed_local).
 3. Ambiguities that remain, and how they are fixed:
      open : unwrapped with a weak pull towards open - short = 180 deg
             (deembed_anchored): assumes a moderate source match, allows its
             ripple but not a sustained 36-deg drift
      load : offset k*36 and slope branch n*36 deg/step (its path delay differs
             from the short's)  -> chosen with the DUT offset by minimum roughness of
             calibrated Gamma_DUT + a passivity penalty (|Gamma| > 1)
      dut  : offset k*36  -> same search. If e00, e11 are small this is nearly a
             pure rotation of Gamma, so the DUT phase offset is only weakly
             determined; the plot shows all 10 alternatives.
 4. Ideal standards: open +1, short -1, load 0.

    python cal_osl.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analysis_phase_deembed as ap
from heterodyne import load_sweep

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "11042026")
FILES = {
    "short": "s11_short_freqsweep_1-2GHz_rf-20dBm_130602.csv",
    "open": "s11_open_freqsweep_1-2GHz_rf-20dBm_130956.csv",
    "load": "s11_load_freqsweep_1-2GHz_rf-20dBm_131253.csv",
    "dut": "s11_dut_freqsweep_1-2GHz_rf-20dBm_131641.csv",
    "bg": "s11_background_dutconnected_freqsweep_1-2GHz_rfoff_132324.csv",
}
Q = ap.Q
PASSIVITY_W = 50.0


def complex_sweep(name):
    rows = load_sweep(os.path.join(D, FILES[name]))
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array(["ref_" in r["flags"] for r in rows])
    z = np.array([r["X_V"] + 1j * r["Y_V"] for r in rows], complex)
    z[bad] = np.nan
    return f, z


def error_terms(ms, mo, ml):
    e00 = ml
    a, b = mo - e00, ms - e00
    e11 = (a + b) / (a - b)
    t = a * (1 - e11)                       # e10*e01
    return e00, e11, t


def gamma(m, e00, e11, t):
    d = m - e00
    return d / (t + e11 * d)


def cost(g, consecutive):
    """Roughness (2nd difference on consecutive points) + passivity penalty."""
    d2 = g[2:] - 2 * g[1:-1] + g[:-2]
    rough = np.nanmean(np.abs(d2[consecutive[1:] & consecutive[:-1]]) ** 2)
    over = np.clip(np.abs(g) - 1, 0, None)
    return rough + PASSIVITY_W * np.nanmean(over ** 2), np.nanmean(np.abs(g) > 1)


def main():
    f, bg = complex_sweep("bg")
    z = {k: complex_sweep(k)[1] - bg for k in ("short", "open", "load", "dut")}
    ok = np.all([~np.isnan(v) for v in z.values()], axis=0) & ~np.isnan(bg)
    fv = f[ok]
    zv = {k: v[ok] for k, v in z.items()}
    step = np.round(np.diff(fv) / ap.STEP_HZ).astype(int)
    consecutive = step == 1
    i_step = np.round((fv - fv[0]) / ap.STEP_HZ)            # frequency index (for slope branches)

    rel = {}
    for k in ("open", "load", "dut"):
        p = np.degrees(np.angle(zv[k] / zv["short"]))
        u, sl, rs = ap.deembed_local(fv, p)
        rel[k] = u
        print(f"{k:5s} rel. to short: local slope {np.nanmedian(sl):+.1f} deg/step, "
              f"step residual std {np.nanstd(rs):.1f} deg, {np.sum(np.abs(rs) > 12)} steps > 12 deg")
    # open: anchored unwrap (open - short stays near 180 deg; ripple allowed, drift not)
    rel["open"] = ap.deembed_anchored(fv, np.degrees(np.angle(zv["open"] / zv["short"])), 180.0)
    print(f"open - short after anchored unwrap: median {np.median(rel['open']):.1f}, "
          f"range {rel['open'].min():.1f}..{rel['open'].max():.1f} deg")

    ms = np.abs(zv["short"]).astype(complex)                  # short as phase reference (0 deg)
    mo = np.abs(zv["open"]) * np.exp(1j * np.radians(rel["open"]))
    amp_l, amp_d = np.abs(zv["load"]), np.abs(zv["dut"])

    results = []
    for nb in (-1, 0, 1):
        for kl in range(10):
            ml = amp_l * np.exp(1j * np.radians(rel["load"] + Q * (kl + nb * i_step)))
            e = error_terms(ms, mo, ml)
            for kd in range(10):
                md = amp_d * np.exp(1j * np.radians(rel["dut"] + Q * kd))
                g = gamma(md, *e)
                c, frac = cost(g, consecutive)
                results.append((c, frac, nb, kl, kd, g, e))
    results.sort(key=lambda r: r[0])
    best = results[0]
    print("\nbest 8 choices (cost, |G|>1 fraction, load slope branch, load k, dut k):")
    for r in results[:8]:
        print(f"  {r[0]:.6f}  {r[1]:5.1%}  n={r[2]:+d}  kl={r[3]}  kd={r[4]}")
    for key, pos in (("load slope branch", 2), ("load k", 3), ("dut k", 4)):
        best_of = {v: min(r[0] for r in results if r[pos] == v) for v in sorted({r[pos] for r in results})}
        print(f"best cost per {key}: " + ", ".join(f"{v}: {cst/results[0][0]:.2f}x" for v, cst in best_of.items()))

    _, frac, nb, kl, kd, g, (e00, e11, t) = best
    # spread over the offsets the data cannot pin down (all load k x DUT k, best branch)
    alts = np.array([r[5] for r in results if r[2] == nb])
    mag_db = 20 * np.log10(np.abs(alts))
    # phase shape: each alternative relative to the chosen one, common rotation removed
    dev = np.degrees(np.angle(alts / g[None, :]))
    dev = (dev - np.degrees(np.angle(np.exp(1j * np.radians(dev)).mean(axis=1)))[:, None] + 180) % 360 - 180
    ph = np.degrees(np.unwrap(np.angle(g)))
    ph -= 360 * np.round(np.median(ph) / 360)
    band = dict(mag_lo=mag_db.min(0), mag_hi=mag_db.max(0), ph_lo=ph + dev.min(0), ph_hi=ph + dev.max(0))
    print(f"|S11| spread over unresolved offsets: median {np.median(band['mag_hi']-band['mag_lo']):.1f} dB, "
          f"max {np.max(band['mag_hi']-band['mag_lo']):.1f} dB; phase-shape spread median "
          f"{np.median(band['ph_hi']-band['ph_lo']):.0f} deg, max {np.max(band['ph_hi']-band['ph_lo']):.0f} deg")
    for what, sel in (("load k (DUT k fixed)", lambda r: r[4] == kd), ("DUT k (load k fixed)", lambda r: r[3] == kl)):
        m = 20 * np.log10(np.abs(np.array([r[5] for r in results if r[2] == nb and sel(r)])))
        print(f"  |S11| spread from {what}: median {np.median(m.max(0) - m.min(0)):.1f} dB")
    print(f"|e11| {np.percentile(20*np.log10(np.abs(e11)), [5, 50, 95]).round(1)} dB, "
          f"|e00/e10e01| {np.percentile(20*np.log10(np.abs(e00/t)), [5, 50, 95]).round(1)} dB (5/50/95 %)")
    plot(f, ok, g, ph, band, e00, e11, t, zv, nb, frac)
    save_csv(fv, g, ph, band)

    # measured standards for the Smith charts: phase relative to the short, plus the
    # short's own de-embedded phase with its linear delay removed (a port extension;
    # a common rotation, so it does not change the calibration)
    us, _, _ = ap.deembed_local(fv, np.degrees(np.angle(zv["short"])))
    chosen = {"short": us, "open": us + rel["open"], "load": us + rel["load"] + Q * (kl + nb * i_step),
              "dut": us + rel["dut"] + Q * kd}
    plot_candidates(f, ok, zv, chosen)
    us = us - np.polyval(np.polyfit(fv, us, 1), fv)
    us += 180 - np.degrees(np.angle(np.exp(1j * np.radians(us)).mean()))   # short centred at -1
    scale = np.median(np.abs(zv["short"]))
    meas = {"short": np.abs(zv["short"]) / scale * np.exp(1j * np.radians(us)),
            "open": np.abs(zv["open"]) / scale * np.exp(1j * np.radians(us + rel["open"])),
            "load": np.abs(zv["load"]) / scale * np.exp(1j * np.radians(us + rel["load"] + Q * (kl + nb * i_step)))}
    plot_smith(fv, meas, g, consecutive)


def save_csv(fv, g, ph, band):
    out = os.path.join(D, "dut_calibrated_osl.csv")
    with open(out, "w") as fh:
        fh.write("freq_Hz,S11_re,S11_im,S11_dB,S11_dB_min,S11_dB_max,"
                 "phase_unwrapped_deg,phase_min_deg,phase_max_deg\n")
        for i, (fi, gi) in enumerate(zip(fv, g)):
            fh.write(f"{fi:.0f},{gi.real:.6g},{gi.imag:.6g},{20*np.log10(abs(gi)):.3f},"
                     f"{band['mag_lo'][i]:.3f},{band['mag_hi'][i]:.3f},{ph[i]:.2f},"
                     f"{band['ph_lo'][i]:.2f},{band['ph_hi'][i]:.2f}\n")
    print("saved", out)


def full(f, ok, v):
    out = np.full(len(f), np.nan, dtype=v.dtype)
    out[ok] = v
    return out


def plot(f, ok, g, ph, band, e00, e11, t, zv, nb, frac):
    x = f / 1e9
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 14),
                           gridspec_kw={"height_ratios": [1.1, 1.1, 0.9, 0.9]})
    ax[0].fill_between(x, full(f, ok, band["mag_lo"]), full(f, ok, band["mag_hi"]), color="tab:blue",
                       alpha=0.2, lw=0, label="spread over unresolved load / DUT 36-deg offsets")
    ax[0].plot(x, full(f, ok, 20 * np.log10(np.abs(g))), color="tab:blue", lw=1.4, label="most likely")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("|S11| (dB)")
    ax[0].set_title(f"DUT S11, OSL-calibrated (RF-off background subtracted, 36-deg jumps de-embedded; "
                    f"{frac:.0%} of points |S11| > 1)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].fill_between(x, full(f, ok, band["ph_lo"]), full(f, ok, band["ph_hi"]), color="tab:orange",
                       alpha=0.25, lw=0, label="spread of the curve shape (unresolved offsets)")
    ax[1].plot(x, full(f, ok, ph), color="tab:orange", lw=1.4, label="most likely (unwrapped)")
    ax[1].set_ylabel("S11 phase (deg)")
    ax[1].set_title("Phase: absolute offset undetermined by k x 36 deg (DUT offset); shape shown")
    ax[1].legend(fontsize=8)
    # error terms
    ax[2].plot(x, full(f, ok, 20 * np.log10(np.abs(e00 / t))), label="|e00 / e10e01| directivity")
    ax[2].plot(x, full(f, ok, 20 * np.log10(np.abs(e11))), label="|e11| source match")
    ax[2].plot(x, full(f, ok, 20 * np.log10(np.abs(t / np.abs(zv["short"]).mean()))),
               label="|e10 e01| / mean |short| (tracking)")
    ax[2].set_ylabel("Error terms (dB)")
    ax[2].legend(fontsize=8)
    # raw (background-subtracted) amplitudes
    for k in ("short", "open", "load", "dut"):
        ax[3].plot(x, full(f, ok, 20 * np.log10(np.abs(zv[k]))), lw=1, label=k)
    ax[3].set_ylabel("Raw |m| - background (dBV)")
    ax[3].set_xlabel("Frequency (GHz)")
    ax[3].legend(fontsize=8, ncol=4)
    for a in ax:
        a.grid(True, alpha=0.3)
        for xv in x[~ok]:
            a.axvline(xv, color="red", alpha=0.15, lw=2)
    fig.tight_layout()
    out = os.path.join(D, "dut_calibrated_osl.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def plot_candidates(f, ok, zv, chosen):
    """For each background-subtracted sweep: the 10 possible phases per point
    (measured + k x 36 deg) and the one the calibration used. The short is
    de-embedded on its own; the others are chosen relative to the short."""
    x = f / 1e9
    names = ("short", "open", "load", "dut")
    fig, ax = plt.subplots(len(names), 1, sharex=True, figsize=(11, 15))
    for a, k in zip(ax, names):
        p = full(f, ok, np.degrees(np.angle(zv[k])))
        cand = (p[:, None] + Q * np.arange(10)[None, :] + 180) % 360 - 180
        a.plot(np.repeat(x[:, None], 10, axis=1), cand, ".", color="0.75", ms=2.5)
        a.plot([], [], ".", color="0.75", label="all 10 candidates (measured + k x 36 deg)")
        a.plot(x, (full(f, ok, chosen[k]) + 180) % 360 - 180, ".", color="tab:blue", ms=4,
               label="used in the calibration")
        a.plot(x, p, "o", color="tab:red", ms=2.5, label="measured (background subtracted)")
        a.set_ylim(-180, 180); a.set_yticks(range(-180, 181, 36))
        a.set_ylabel("Phase (deg)")
        a.set_title(k + (": de-embedded on its own" if k == "short" else ": chosen relative to the short"))
        a.grid(True, alpha=0.3)
        for xv in x[~ok]:
            a.axvline(xv, color="red", alpha=0.15, lw=2)
    ax[0].legend(fontsize=8, loc="upper right", ncol=3)
    ax[-1].set_xlabel("Frequency (GHz)")
    fig.tight_layout()
    out = os.path.join(D, "osl_dut_phase_candidates.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def plot_smith(fv, meas, g, consecutive):
    """Separate Smith charts: measured open, short, load (uncorrected) and the
    calibrated DUT, coloured by frequency. Lines break at the no-lock gaps."""
    import skrf
    from matplotlib.collections import LineCollection
    panels = [("open (measured)", meas["open"]), ("short (measured)", meas["short"]),
              ("load (measured)", meas["load"]), ("DUT, OSL-calibrated", g)]
    fig, axs = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
    norm = plt.Normalize(fv[0] / 1e9, fv[-1] / 1e9)
    for a, (name, z) in zip(axs.flat, panels):
        skrf.plotting.smith(ax=a, smithR=1, chart_type="z", draw_labels=True)
        pts = np.column_stack([z.real, z.imag])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)[consecutive]
        lc = LineCollection(segs, cmap="viridis", norm=norm, lw=1.6)
        lc.set_array((fv[:-1] / 1e9)[consecutive])
        a.add_collection(lc)
        sc = a.scatter(z.real, z.imag, c=fv / 1e9, cmap="viridis", norm=norm, s=6, zorder=3)
        a.plot(z.real[0], z.imag[0], "o", mfc="none", mec="k", ms=8, label="1 GHz")
        a.plot(z.real[-1], z.imag[-1], "s", mfc="none", mec="k", ms=8, label="2 GHz")
        lim = max(1.05, np.nanmax(np.abs(z)) * 1.05)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_title(name)
        a.legend(fontsize=8, loc="lower right")
    fig.colorbar(sc, ax=axs, shrink=0.6, label="Frequency (GHz)")
    fig.suptitle("Standards: background-subtracted, 36-deg jumps de-embedded, short's delay removed, "
                 "normalised to median |short| (uncorrected)\nDUT: OSL-calibrated; its rotation is only "
                 "known to within k x 36 deg", fontsize=10)
    out = os.path.join(D, "osl_smith.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
