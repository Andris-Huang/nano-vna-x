"""Spectrum on the FieldFox N9918B in SA mode: one wide sweep + a narrow zoom on each harmonic of f0.

Usage: python src/instruments/ff_sa_spectrum.py --f0 2.4e9 [--start 10e6] [--stop 26.5e9] [--points 10001]
                                    [--rbw 3e6] [--atten 30] [--ref 20] [--nmax 11]
                                    [--zoom-span 2e6] [--zoom-rbw 10e3] [--name srd_comb]

Saves data/<MMDDYYYY>/fieldfox_sa/<name>_<HHMMSS>.npz/.csv/_meta.json/.png and leaves the FieldFox
in SA mode, sweeping continuously over the wide span. It does not touch any signal generator.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, socket, sys, time
from datetime import datetime

import numpy as np

from ff_s2p import BoundFieldFox


def sweep(ff, start, stop, points, rbw):
    ff.write(f"SENS:FREQ:STAR {start}")
    ff.write(f"SENS:FREQ:STOP {stop}")
    ff.write(f"SENS:SWE:POIN {points}")
    ff.write(f"SENS:BAND:RES {rbw}")
    ff.write("INIT")
    ff.query("*OPC?", timeout=300)
    p = np.array(ff.query("TRAC1:DATA?", timeout=60).split(","), float)
    return np.linspace(start, stop, len(p)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f0", type=float, required=True)
    ap.add_argument("--start", type=float, default=10e6)
    ap.add_argument("--stop", type=float, default=26.5e9)
    ap.add_argument("--points", type=int, default=10001)
    ap.add_argument("--rbw", type=float, default=3e6)
    ap.add_argument("--atten", type=float, default=30)
    ap.add_argument("--ref", type=float, default=20)
    ap.add_argument("--nmax", type=int, default=11)
    ap.add_argument("--zoom-span", type=float, default=2e6)
    ap.add_argument("--zoom-rbw", type=float, default=10e3)
    ap.add_argument("--name", default="sa_spectrum")
    ap.add_argument("--ip", default="169.254.1.13")
    ap.add_argument("--src", default="169.254.105.229")
    a = ap.parse_args()

    ff = BoundFieldFox(a.ip, a.src or None)
    ff.write("*CLS")
    idn = ff.query("*IDN?")
    ff.write("INST:SEL 'SA'")
    ff.query("*OPC?", timeout=30)
    ff.write("INIT:CONT 0")
    ff.write("FORM:DATA ASC,0")
    ff.write("SENS:POW:RF:ATT:AUTO 0")
    ff.write(f"SENS:POW:RF:ATT {a.atten}")
    ff.write(f"DISP:WIND:TRAC:Y:RLEV {a.ref}")
    ff.write("SENS:BAND:RES:AUTO 0")
    ff.write("TRAC1:TYPE CLRW")
    ff.query("*OPC?")

    t0 = time.time()
    fw, pw = sweep(ff, a.start, a.stop, a.points, a.rbw)
    print(f"wide: {fw[0]/1e9:.3f}-{fw[-1]/1e9:.3f} GHz, {len(pw)} pts, RBW {a.rbw/1e6:g} MHz, "
          f"max {pw.max():+.1f} dBm @ {fw[pw.argmax()]/1e9:.4f} GHz, floor (median) {np.median(pw):.1f} dBm",
          flush=True)

    harm = []
    zooms = {}
    for n in range(1, a.nmax + 1):
        fc = n * a.f0
        if fc + a.zoom_span / 2 > a.stop:
            break
        fz, pz = sweep(ff, fc - a.zoom_span / 2, fc + a.zoom_span / 2, 401, a.zoom_rbw)
        k = pz.argmax()
        harm.append(dict(n=n, f_nom_Hz=fc, f_peak_Hz=float(fz[k]), p_dBm=float(pz[k]),
                         floor_dBm=float(np.median(pz))))
        zooms[n] = (fz, pz)
        print(f"  H{n:<2d} {fc/1e9:7.3f} GHz: {pz[k]:+7.2f} dBm  (offset {(fz[k]-fc)/1e3:+.1f} kHz, "
              f"floor {np.median(pz):.1f} dBm)", flush=True)
    settings = {k: ff.query(q) for k, q in [("atten_dB", "SENS:POW:RF:ATT?"), ("ref_dBm", "DISP:WIND:TRAC:Y:RLEV?"),
                                             ("detector", "SENS:DET:FUNC?"), ("vbw_Hz", "SENS:BAND:VID?")]}
    errs = ff.errors()

    # leave it live on the wide span
    ff.write(f"SENS:FREQ:STAR {a.start}")
    ff.write(f"SENS:FREQ:STOP {a.stop}")
    ff.write(f"SENS:SWE:POIN {a.points}")
    ff.write(f"SENS:BAND:RES {a.rbw}")
    ff.write("INIT:CONT 1")
    errs += ff.errors()
    ff.close()

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "fieldfox_sa")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    np.savez(base + ".npz", f_wide=fw, p_wide=pw,
             **{f"f_zoom_H{n}": v[0] for n, v in zooms.items()}, **{f"p_zoom_H{n}": v[1] for n, v in zooms.items()})
    np.savetxt(base + ".csv", np.column_stack([fw, pw]), delimiter=",", header="freq_Hz,power_dBm",
               comments="", fmt="%.6f")
    meta = dict(idn=idn, time=now.isoformat(timespec="seconds"), total_s=round(time.time() - t0, 1),
                args=vars(a), settings=settings, harmonics=harm, errors=errs)
    json.dump(meta, open(base + "_meta.json", "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(fw / 1e9, pw, lw=.6, color="C0", label=f"wide sweep, RBW {a.rbw/1e6:g} MHz")
    if harm:
        ax.plot([h["f_peak_Hz"] / 1e9 for h in harm], [h["p_dBm"] for h in harm], "o", color="C3", ms=5,
                label=f"harmonic level (zoom, RBW {a.zoom_rbw/1e3:g} kHz)")
        for h in harm:
            ax.annotate(f"H{h['n']}\n{h['p_dBm']:+.1f}", (h["f_peak_Hz"] / 1e9, h["p_dBm"]),
                        textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xlabel("GHz"); ax.set_ylabel("dBm"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax.set_xlim(a.start / 1e9, a.stop / 1e9)
    ax.set_title(f"{a.name}: FieldFox SA, f0 = {a.f0/1e9:g} GHz, atten {settings['atten_dB']} dB "
                 f"(levels at the SA input)")
    fig.tight_layout(); fig.savefig(base + ".png", dpi=120)
    print(f"errors: {errs or 'none'}; saved {base}.npz/.csv/.png")


if __name__ == "__main__":
    main()
