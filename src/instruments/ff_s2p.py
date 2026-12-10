"""Full 2-port S-parameter sweep on the FieldFox N9918B, saved as Touchstone .s2p.

Usage: python src/instruments/ff_s2p.py [--start 30e3] [--stop 10e9] [--slice 2e9] [--points 401]
                            [--name bpf] [--ip 169.254.1.13] [--src 169.254.105.229]

Sweeps back-to-back windows on a --slice grid (30k-2G, 2-4G, ... 8-10G), each window measured
for S11, S21, S12, S22 with --points points. Windows share their edge frequency; the duplicate
is dropped (the lower window's point is kept) so the .s2p frequency axis is strictly increasing.

--src binds the socket to the bench Ethernet adapter, so the connection does not go out
another adapter that also owns a 169.254.x.x address (e.g. Tailscale).

Saves <outdir or data/<MMDDYYYY>/fieldfox>/<name>_<HHMMSS>.s2p (# Hz S RI R 50), _meta.json and .png.
Restores the instrument's previous param/start/stop/points/continuous state afterwards.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, socket, sys, time
from datetime import datetime

import numpy as np

from ff_sweep import FieldFox, windows

PARAMS = ["S11", "S21", "S12", "S22"]  # Touchstone 2-port column order


class BoundFieldFox(FieldFox):
    def __init__(self, ip, src=None, timeout=10):
        self.s = socket.create_connection((ip, 5025), timeout=5,
                                          source_address=(src, 0) if src else None)
        self.s.settimeout(timeout)
        self.f = self.s.makefile("rb")


def measure(ip="169.254.1.13", src="169.254.105.229", start=30e3, stop=10e9, slice_=2e9,
            points=401, log=print):
    """Windowed 4-param sweep. Returns f (N,), S (N,4) in PARAMS order, meta dict."""
    wins = windows(start, stop, slice_)
    ff = BoundFieldFox(ip, src or None)
    ff.write("*CLS")
    idn = ff.query("*IDN?")
    prev = {k: ff.query(q) for k, q in [("start", "SENS:FREQ:STAR?"), ("stop", "SENS:FREQ:STOP?"),
                                         ("points", "SENS:SWE:POIN?"), ("cont", "INIT:CONT?"),
                                         ("param", "CALC:PAR1:DEF?")]}
    ff.write("INST:SEL 'NA'")
    ff.write("FORM:DATA ASC,0")
    ff.write("INIT:CONT 0")
    settings = dict(points_per_window=points, slice_Hz=slice_,
                    ifbw_Hz=float(ff.query("SENS:BWID?")), power_dBm=float(ff.query("SOUR:POW?")),
                    avg=int(ff.query("SENS:AVER:COUN?")))
    F, S, wlog = [], [], []
    t_all = time.time()
    try:
        for i, (lo, hi) in enumerate(wins):
            cols, f_ref = [], None
            for p in PARAMS:
                ff.write(f"CALC:PAR1:DEF {p}")
                ff.write("CALC:PAR1:SEL")
                f, s, dt = ff.sweep(lo, hi, points)
                if f_ref is not None and not np.allclose(f, f_ref):
                    raise RuntimeError(f"frequency grid changed between params in window {i}")
                f_ref = f
                cols.append(s)
                wlog.append(dict(slice=i, param=p, start_Hz=f[0], stop_Hz=f[-1], points=len(f),
                                 sweep_s=round(dt, 2)))
            k = 1 if i > 0 else 0  # drop shared edge point
            F.append(f_ref[k:]); S.append(np.column_stack(cols)[k:])
            log(f"window {i}: {f_ref[0]/1e9:.4f}-{f_ref[-1]/1e9:.4f} GHz, 4 params x {len(f_ref)} pts")
    finally:
        total_s = time.time() - t_all
        errs = ff.errors()
        ff.write(f"CALC:PAR1:DEF {prev['param']}")
        ff.write("CALC:PAR1:SEL")
        ff.write(f"SENS:FREQ:STAR {prev['start']}")
        ff.write(f"SENS:FREQ:STOP {prev['stop']}")
        ff.write(f"SENS:SWE:POIN {prev['points']}")
        ff.write(f"INIT:CONT {prev['cont']}")
        errs += ff.errors()
        ff.close()
    meta = dict(idn=idn, time=datetime.now().isoformat(timespec="seconds"), total_s=round(total_s, 2),
                settings=settings, n_windows=len(wins), windows=wlog, previous=prev, errors=errs)
    return np.concatenate(F), np.vstack(S), meta


def save_s2p(path, f, S, comments=()):
    with open(path, "w") as fh:
        for c in comments:
            fh.write(f"! {c}\n")
        fh.write("! freq  ReS11 ImS11  ReS21 ImS21  ReS12 ImS12  ReS22 ImS22\n")
        fh.write("# Hz S RI R 50\n")
        for fi, row in zip(f, S):
            fh.write(f"{fi:.6f} " + " ".join(f"{v.real:.9e} {v.imag:.9e}" for v in row) + "\n")


def load_s2p(path):
    """Read a 2-port RI Touchstone written by save_s2p. Returns f, S (N,4) [S11,S21,S12,S22]."""
    d = np.loadtxt(path, comments=["!", "#"])
    return d[:, 0], d[:, 1::2] + 1j * d[:, 2::2]


def plot_s2p(path, f, S, title, edges=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    db = 20 * np.log10(np.abs(S) + 1e-30)
    ph = np.degrees(np.angle(S))
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 7))
    for j, p in enumerate(PARAMS):
        ax1.plot(f / 1e9, db[:, j], lw=.8, label=p)
    ax2.plot(f / 1e9, ph[:, 1], lw=.6, color="C1", label="S21")
    for e in edges:
        for ax in (ax1, ax2):
            ax.axvline(e / 1e9, color="k", lw=.4, ls=":", alpha=.5)
    ax1.set_ylabel("|S| (dB)"); ax1.grid(alpha=.3); ax1.legend(ncol=4)
    ax2.set_ylabel("S21 phase (deg)"); ax2.set_xlabel("GHz"); ax2.grid(alpha=.3); ax2.legend()
    ax1.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=30e3)
    ap.add_argument("--stop", type=float, default=10e9)
    ap.add_argument("--slice", type=float, default=2e9)
    ap.add_argument("--points", type=int, default=401)
    ap.add_argument("--name", default="s2p")
    ap.add_argument("--outdir", default=None, help="default data/<MMDDYYYY>/fieldfox")
    ap.add_argument("--ip", default="169.254.1.13")
    ap.add_argument("--src", default="169.254.105.229", help="local address to bind ('' = any)")
    a = ap.parse_args()

    f, S, meta = measure(a.ip, a.src, a.start, a.stop, a.slice, a.points,
                         log=lambda m: print(m, flush=True))
    st = meta["settings"]
    now = datetime.now()
    outdir = a.outdir or os.path.join("data", now.strftime("%m%d%Y"), "fieldfox")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    save_s2p(base + ".s2p", f, S, [
        f"FieldFox {meta['idn']}",
        f"{meta['time']}  {meta['n_windows']} windows x {a.points} pts, power {st['power_dBm']:+.1f} dBm, "
        f"IFBW {st['ifbw_Hz']:g} Hz, avg {st['avg']}"])
    with open(base + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    edges = [lo for lo, _ in windows(a.start, a.stop, a.slice)[1:]]
    plot_s2p(base + ".png", f, S, f"{a.name}: FieldFox {st['power_dBm']:+.1f} dBm, IFBW "
             f"{st['ifbw_Hz']/1e3:g} kHz, {meta['n_windows']} x {a.points} pts (dotted = window edges)",
             edges)

    db21 = 20 * np.log10(np.abs(S[:, 1]) + 1e-30)
    i = np.argmax(db21)
    print(f"total {meta['total_s']:.1f} s, {len(f)} points, errors: {meta['errors'] or 'none'}")
    print(f"|S21| peak {db21[i]:+.2f} dB @ {f[i]/1e9:.4f} GHz")
    print("saved", base + ".s2p")
    print("plot ", base + ".png")


if __name__ == "__main__":
    main()
