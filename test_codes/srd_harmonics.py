"""H1/H2/H3 of the SRD chain vs source power and frequency, read on the FieldFox SA.

Chain (12/07): N5181A .12 -> LNA -> BFCN-2435+ BPF -> SRD -> FieldFox N9918B SA (.13)

Usage: python test_codes/srd_harmonics.py [--pmin -3] [--pmax 3] [--np 10] [--fmin 2.4e9] [--fmax 2.5e9] [--nf 100]
                                   [--span 1e6] [--rbw 10e3] [--atten 30] [--name srd_harm]
Outer loop: power, inner loop: frequency. At each point the SA zooms on n*f (n = 1..3).
The source power is never set above MAX_SRC_DBM (LNA in the chain). The generator and the SA are
returned to the state they were found in. Results are saved after every power step.
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, socket, sys, time
from datetime import datetime

import numpy as np

from ff_s2p import BoundFieldFox

MAX_SRC_DBM = 3.0
GEN_IP, FF_IP, SRC = "169.254.1.12", "169.254.1.13", "169.254.105.229"


class Gen:
    def __init__(self):
        self.s = socket.create_connection((GEN_IP, 5025), timeout=5, source_address=(SRC, 0))
        self.f = self.s.makefile("rb")

    def write(self, c):
        self.s.sendall((c + "\n").encode())

    def query(self, c):
        self.write(c)
        return self.f.readline().decode().strip()

    def set_power(self, p):
        if p > MAX_SRC_DBM + 1e-9:
            raise ValueError(f"refusing source power {p} dBm > {MAX_SRC_DBM} dBm")
        self.write(f"POW {p:.3f}")
        self.query("*OPC?")

    def set_freq(self, f):
        self.write(f"FREQ {f:.1f}")
        self.query("*OPC?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmin", type=float, default=-3)
    ap.add_argument("--pmax", type=float, default=3)
    ap.add_argument("--np", type=int, default=10)
    ap.add_argument("--fmin", type=float, default=2.4e9)
    ap.add_argument("--fmax", type=float, default=2.5e9)
    ap.add_argument("--nf", type=int, default=100)
    ap.add_argument("--span", type=float, default=1e6)
    ap.add_argument("--rbw", type=float, default=10e3)
    ap.add_argument("--points", type=int, default=201)
    ap.add_argument("--atten", type=float, default=30)
    ap.add_argument("--name", default="srd_harm")
    a = ap.parse_args()
    P = np.linspace(a.pmin, a.pmax, a.np)
    F = np.linspace(a.fmin, a.fmax, a.nf)
    if P.max() > MAX_SRC_DBM:
        raise SystemExit(f"pmax {P.max()} > {MAX_SRC_DBM} dBm")

    gen = Gen()
    gprev = {k: gen.query(q) for k, q in [("freq", "FREQ?"), ("pow", "POW?"), ("outp", "OUTP?")]}
    ff = BoundFieldFox(FF_IP, SRC)
    ff.write("*CLS")
    if ff.query("INST:SEL?").strip('"') != "SA":
        raise SystemExit("FieldFox is not in SA mode")
    fprev = {k: ff.query(q) for k, q in [("start", "SENS:FREQ:STAR?"), ("stop", "SENS:FREQ:STOP?"),
                                         ("points", "SENS:SWE:POIN?"), ("rbw", "SENS:BAND:RES?"),
                                         ("atten", "SENS:POW:RF:ATT?"), ("cont", "INIT:CONT?")]}
    ff.write("INIT:CONT 0")
    ff.write("FORM:DATA ASC,0")
    ff.write("SENS:POW:RF:ATT:AUTO 0")
    ff.write(f"SENS:POW:RF:ATT {a.atten}")
    ff.write("SENS:BAND:RES:AUTO 0")
    ff.write(f"SENS:BAND:RES {a.rbw}")
    ff.write(f"SENS:SWE:POIN {a.points}")
    ff.write(f"SENS:FREQ:SPAN {a.span}")
    ff.query("*OPC?")

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "fieldfox_sa")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    H = np.full((a.np, a.nf, 3), np.nan)     # peak dBm
    FO = np.full((a.np, a.nf, 3), np.nan)    # peak offset from n*f (Hz)
    FL = np.full((a.np, a.nf, 3), np.nan)    # median of zoom trace (floor), dBm
    meta = dict(time=now.isoformat(timespec="seconds"),
                chain="N5181A .12 -> LNA -> BFCN-2435+ -> SRD -> FieldFox SA", args=vars(a),
                gen_prev=gprev, sa_prev=fprev, gen_idn=gen.query("*IDN?"), sa_idn=ff.query("*IDN?"))

    def save():
        np.savez(base + ".npz", P=P, F=F, H=H, f_offset=FO, floor=FL)
        json.dump(meta, open(base + "_meta.json", "w"), indent=2)

    t0 = time.time()
    try:
        gen.set_power(P[0])          # set power before (re)enabling output
        gen.write("OUTP 1")
        for i, p in enumerate(P):
            gen.set_power(p)
            for j, f in enumerate(F):
                gen.set_freq(f)
                for n in (1, 2, 3):
                    ff.write(f"SENS:FREQ:CENT {n * f:.1f}")
                    ff.write("INIT")
                    ff.query("*OPC?", timeout=60)
                    tr = np.array(ff.query("TRAC1:DATA?", timeout=30).split(","), float)
                    k = int(tr.argmax())
                    H[i, j, n - 1] = tr[k]
                    FO[i, j, n - 1] = (k / (len(tr) - 1) - 0.5) * a.span
                    FL[i, j, n - 1] = np.median(tr)
            el = time.time() - t0
            print(f"P {p:+.2f} dBm done ({i+1}/{a.np}, {el:.0f} s): H1 {np.nanmean(H[i,:,0]):+.1f}, "
                  f"H2 {np.nanmean(H[i,:,1]):+.1f}, H3 {np.nanmean(H[i,:,2]):+.1f} dBm (band mean)", flush=True)
            meta["elapsed_s"] = round(el, 1)
            save()
    finally:
        meta["errors_sa"] = ff.errors()
        # restore generator: power first, then frequency, then output state
        gen.set_power(min(float(gprev["pow"]), MAX_SRC_DBM))
        gen.set_freq(float(gprev["freq"]))
        gen.write(f"OUTP {gprev['outp']}")
        gen.query("*OPC?")
        meta["gen_restored"] = {k: gen.query(q) for k, q in [("freq", "FREQ?"), ("pow", "POW?"), ("outp", "OUTP?")]}
        ff.write(f"SENS:FREQ:STAR {fprev['start']}")
        ff.write(f"SENS:FREQ:STOP {fprev['stop']}")
        ff.write(f"SENS:SWE:POIN {fprev['points']}")
        ff.write(f"SENS:BAND:RES {fprev['rbw']}")
        ff.write(f"SENS:POW:RF:ATT {fprev['atten']}")
        ff.write(f"INIT:CONT {fprev['cont']}")
        meta["errors_sa"] += ff.errors()
        save()
        ff.close(); gen.s.close()
    print(f"done in {time.time()-t0:.0f} s; restored gen {meta['gen_restored']}; SA errors {meta['errors_sa'] or 'none'}")
    print("saved", base + ".npz")


if __name__ == "__main__":
    main()
