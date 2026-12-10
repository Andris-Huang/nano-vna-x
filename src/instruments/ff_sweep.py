"""S-parameter sweep on the FieldFox N9918B (169.254.1.13, SCPI socket 5025).

Usage: python ff_sweep.py [--param S21] [--start 30e3] [--stop 26.5e9] [--points 1001]
                          [--slice 1e9] [--name s21_full] [--no-restore]

Without --slice: one sweep start..stop with --points points.
With --slice W: back-to-back windows on a W grid (e.g. 30k-1G, 1-2G, ..., 26-26.5G), each a
single sweep with --points points. Adjacent windows share their edge frequency (both kept;
the `slice` column tells them apart).

Saves data/<MMDDYYYY>/fieldfox/<name>_<HHMMSS>.csv (+ _meta.json, .png).
Restores the instrument's previous param/start/stop/points/continuous state afterwards
unless --no-restore is given.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, math, os, socket, time
from datetime import datetime

import numpy as np

ADDR = ("169.254.1.13", 5025)


class FieldFox:
    def __init__(self, addr=ADDR, timeout=10):
        self.s = socket.create_connection(addr, timeout=5)
        self.s.settimeout(timeout)
        self.f = self.s.makefile("rb")

    def write(self, cmd):
        self.s.sendall((cmd + "\n").encode())

    def query(self, cmd, timeout=None):
        if timeout:
            self.s.settimeout(timeout)
        self.write(cmd)
        out = self.f.readline().decode().strip()
        if timeout:
            self.s.settimeout(10)
        return out

    def errors(self):
        errs = []
        for _ in range(20):
            e = self.query("SYST:ERR?")
            if e.startswith("+0") or e.startswith("0"):
                break
            errs.append(e)
        return errs

    def close(self):
        self.s.close()

    def sweep(self, start, stop, points):
        """Single sweep over [start, stop]; returns (f, s, sweep_seconds)."""
        self.write(f"SENS:FREQ:STAR {start}")
        self.write(f"SENS:FREQ:STOP {stop}")
        self.write(f"SENS:SWE:POIN {points}")
        t0 = time.time()
        self.write("INIT")
        self.query("*OPC?", timeout=300)
        dt = time.time() - t0
        raw = np.array(self.query("CALC:DATA:SDATA?", timeout=60).split(","), float)
        s = raw[0::2] + 1j * raw[1::2]
        f = np.array(self.query("SENS:FREQ:DATA?", timeout=60).split(","), float)
        return f, s, dt


def windows(start, stop, width):
    """Windows on a `width` grid: [start, next grid line], ..., [last grid line, stop]."""
    edges = [start]
    k = math.floor(start / width) + 1
    while k * width < stop:
        edges.append(k * width)
        k += 1
    edges.append(stop)
    return list(zip(edges[:-1], edges[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="S21")
    ap.add_argument("--start", type=float, default=30e3)
    ap.add_argument("--stop", type=float, default=26.5e9)
    ap.add_argument("--points", type=int, default=1001)
    ap.add_argument("--slice", type=float, default=None, help="window width in Hz (e.g. 1e9)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-restore", action="store_true")
    a = ap.parse_args()
    name = a.name or f"{a.param.lower()}_full" + (f"_{a.slice/1e9:g}GHz_slices" if a.slice else "")
    wins = windows(a.start, a.stop, a.slice) if a.slice else [(a.start, a.stop)]

    ff = FieldFox()
    ff.write("*CLS")
    idn = ff.query("*IDN?")
    prev = {k: ff.query(q) for k, q in [("start", "SENS:FREQ:STAR?"), ("stop", "SENS:FREQ:STOP?"),
                                         ("points", "SENS:SWE:POIN?"), ("cont", "INIT:CONT?"),
                                         ("param", "CALC:PAR1:DEF?")]}

    ff.write("INST:SEL 'NA'")
    ff.write(f"CALC:PAR1:DEF {a.param}")
    ff.write("CALC:PAR1:SEL")
    ff.write("FORM:DATA ASC,0")
    ff.write("INIT:CONT 0")
    settings = {
        "points_per_window": a.points,
        "ifbw_Hz": float(ff.query("SENS:BWID?")),
        "power_dBm": float(ff.query("SOUR:POW?")),
        "avg": int(ff.query("SENS:AVER:COUN?")),
        "param": ff.query("CALC:PAR1:DEF?"),
        "slice_Hz": a.slice,
    }

    F, S, IDX, wlog = [], [], [], []
    t_all = time.time()
    for i, (lo, hi) in enumerate(wins):
        f, s, dt = ff.sweep(lo, hi, a.points)
        F.append(f); S.append(s); IDX.append(np.full(len(f), i))
        wlog.append(dict(slice=i, start_Hz=f[0], stop_Hz=f[-1], points=len(f), sweep_s=round(dt, 2)))
        print(f"slice {i:2d}: {f[0]/1e9:7.4f}-{f[-1]/1e9:7.4f} GHz, {len(f)} pts, {dt:.2f} s", flush=True)
    total_s = time.time() - t_all
    errs = ff.errors()

    if not a.no_restore:
        ff.write(f"CALC:PAR1:DEF {prev['param']}")
        ff.write("CALC:PAR1:SEL")
        ff.write(f"SENS:FREQ:STAR {prev['start']}")
        ff.write(f"SENS:FREQ:STOP {prev['stop']}")
        ff.write(f"SENS:SWE:POIN {prev['points']}")
        ff.write(f"INIT:CONT {prev['cont']}")
        errs += ff.errors()
    ff.close()

    f, s, idx = np.concatenate(F), np.concatenate(S), np.concatenate(IDX)
    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "fieldfox")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{name}_{now.strftime('%H%M%S')}")
    db = 20 * np.log10(np.abs(s) + 1e-30)
    ph = np.degrees(np.angle(s))
    np.savetxt(base + ".csv", np.column_stack([idx, f, s.real, s.imag, db, ph]), delimiter=",",
               header="slice,freq_Hz,re,im,mag_dB,phase_deg", comments="", fmt="%.9g")
    meta = dict(idn=idn, time=now.isoformat(timespec="seconds"), total_s=round(total_s, 2),
                settings=settings, windows=wlog, previous=prev, restored=not a.no_restore, errors=errs)
    with open(base + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 6.5))
    for i in range(len(wins)):
        m = idx == i
        ax1.plot(f[m] / 1e9, db[m], lw=.7)
        ax2.plot(f[m] / 1e9, ph[m], lw=.4)
    ax1.set_ylabel(f"|{settings['param']}| (dB)"); ax1.grid(alpha=.3)
    ax2.set_ylabel("phase (deg)"); ax2.set_xlabel("GHz"); ax2.grid(alpha=.3)
    ax1.set_title(f"FieldFox {settings['param']}  {settings['power_dBm']:+.1f} dBm, IFBW "
                  f"{settings['ifbw_Hz']/1e3:g} kHz, {len(wins)} window(s) x {a.points} pts")
    fig.tight_layout(); fig.savefig(base + ".png", dpi=120)

    print(f"total {total_s:.1f} s, {len(f)} points, errors: {errs or 'none'}, restored: {not a.no_restore}")
    print("saved", base + ".csv")
    i = np.argmax(db)
    print(f"|S| max {db[i]:+.2f} dB @ {f[i]/1e9:.4f} GHz; min {db.min():+.2f} dB @ {f[np.argmin(db)]/1e9:.4f} GHz")


if __name__ == "__main__":
    main()
