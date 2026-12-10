"""Sweep the LO source (N5181A MXG .12) alone and read the FieldFox SA peak power at f_LO and 2*f_LO.

The RF source (E4438C) is not touched. The MXG and SA settings are restored afterwards; the MXG output
ends in the state it was found in.

usage: python test_codes/lo_power_sweep.py [--fstart 2.4e9] [--fstop 2.5e9] [--nf 101] [--p-lo -3]
                                           [--span 100e3] [--rbw 1e3] [--atten 30] [--name lo_pow]
       python test_codes/lo_power_sweep.py --replot <npz>
Saves data/<date>/comb/<name>_HHMMSS.npz/_meta.json/.png
"""
import os as _os, sys as _sys
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench_v2 import Gen, SRC_IP, LO_IP
from ff_s2p import BoundFieldFox

FF_IP = "169.254.1.13"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fstart", type=float, default=2.4e9)
    ap.add_argument("--fstop", type=float, default=2.5e9)
    ap.add_argument("--nf", type=int, default=101)
    ap.add_argument("--p-lo", type=float, default=-3.0)
    ap.add_argument("--span", type=float, default=100e3)
    ap.add_argument("--rbw", type=float, default=1e3)
    ap.add_argument("--points", type=int, default=201)
    ap.add_argument("--atten", type=float, default=30.0)
    ap.add_argument("--settle", type=float, default=0.05)
    ap.add_argument("--name", default="lo_pow")
    a = ap.parse_args()
    F = np.linspace(a.fstart, a.fstop, a.nf)
    HARM = (1, 2)

    lo = Gen("lo", LO_IP, SRC_IP)        # +3 dBm cap from bench_v2.MAX_DBM
    lprev = lo.state()
    ff = BoundFieldFox(FF_IP, SRC_IP)
    ff.write("*CLS")
    if ff.query("INST:SEL?").strip('"') != "SA":
        raise SystemExit("FieldFox is not in SA mode")
    sa_q = [("cent", "SENS:FREQ:CENT?"), ("span", "SENS:FREQ:SPAN?"), ("points", "SENS:SWE:POIN?"),
            ("rbw", "SENS:BAND:RES?"), ("rbw_auto", "SENS:BAND:RES:AUTO?"), ("att", "SENS:POW:RF:ATT?"),
            ("att_auto", "SENS:POW:RF:ATT:AUTO?"), ("cont", "INIT:CONT?")]
    sprev = {k: ff.query(q) for k, q in sa_q}
    ff.write("INIT:CONT 0"); ff.write("FORM:DATA ASC,0")
    ff.write("SENS:POW:RF:ATT:AUTO 0"); ff.write(f"SENS:POW:RF:ATT {a.atten}")
    ff.write("SENS:BAND:RES:AUTO 0"); ff.write(f"SENS:BAND:RES {a.rbw}")
    ff.write(f"SENS:SWE:POIN {a.points}"); ff.write(f"SENS:FREQ:SPAN {a.span:.1f}")
    ff.query("*OPC?")

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "comb")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    P, FO, FL = (np.full((a.nf, len(HARM)), np.nan) for _ in range(3))
    meta = dict(time=now.isoformat(timespec="seconds"),
                chain="N5181A .12 (LO) -> ... -> FieldFox SA, read at f_LO and 2*f_LO; E4438C untouched",
                args=vars(a), lo_prev=lprev, sa_prev=sprev)

    def save():
        np.savez(base + ".npz", f_lo=F, harm=np.array(HARM), p=P, f_off=FO, floor=FL, p_lo=a.p_lo)
        json.dump(meta, open(base + "_meta.json", "w"), indent=2)

    t0 = time.time()
    try:
        lo.set_power(a.p_lo); lo.set_freq(F[0]); lo.output(True)
        for j, f in enumerate(F):
            lo.set_freq(f)
            time.sleep(a.settle)
            for k, n in enumerate(HARM):
                ff.write(f"SENS:FREQ:CENT {n * f:.1f}")
                ff.write("INIT"); ff.query("*OPC?", timeout=60)
                tr = np.array(ff.query("TRAC1:DATA?", timeout=30).split(","), float)
                i = int(tr.argmax())
                P[j, k], FL[j, k], FO[j, k] = tr[i], np.median(tr), (i / (len(tr) - 1) - 0.5) * a.span
            if j % 10 == 0 or j == a.nf - 1:
                print(f"{j+1}/{a.nf} f_LO {f/1e9:.3f} GHz: H1 {P[j,0]:+.2f}, H2 {P[j,1]:+.2f} dBm "
                      f"(floor {FL[j,0]:.0f}/{FL[j,1]:.0f}) "
                      f"{time.time()-t0:.0f} s", flush=True)
                save()
    finally:
        lo.output(False)
        meta["errors"] = {"lo": lo.errors(), "sa": ff.errors()}
        lo.restore(lprev)
        meta["lo_restored"] = lo.state()
        for k, cmd in (("rbw", "SENS:BAND:RES"), ("rbw_auto", "SENS:BAND:RES:AUTO"), ("points", "SENS:SWE:POIN"),
                       ("att", "SENS:POW:RF:ATT"), ("att_auto", "SENS:POW:RF:ATT:AUTO"),
                       ("cent", "SENS:FREQ:CENT"), ("span", "SENS:FREQ:SPAN"), ("cont", "INIT:CONT")):
            ff.write(f"{cmd} {sprev[k]}")
        meta["errors"]["sa_restore"] = ff.errors()
        meta["elapsed_s"] = round(time.time() - t0, 1)
        save()
        lo.close(); ff.close()
    plot(base + ".npz")
    print(f"done in {time.time()-t0:.0f} s; LO off and restored; errors {meta['errors']}")


def plot(path):
    d = np.load(path)
    f = d["f_lo"] / 1e9
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for k, (n, c) in enumerate(zip(d["harm"], ("C0", "C3"))):
        ax.plot(f, d["p"][:, k], "-", color=c, lw=1.6, label="fundamental (f_in)" if n == 1 else f"H{n} ({n}·f_in)")
        ax.plot(f, d["floor"][:, k], ":", color=c, lw=0.8, alpha=0.6)
    ax.set(xlabel="input frequency f_in = f_LO (GHz)", ylabel="SA peak power (dBm)",
           title=f"LO sweep (N5181A, P_LO {float(d['p_lo']):.0f} dBm) read on FieldFox SA — {os.path.basename(path)}")
    ax.grid(alpha=0.3); ax.legend(title="dotted: trace median (floor)", fontsize=9)
    out = os.path.splitext(path)[0] + ".png"
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--replot":
        plot(_sys.argv[2])
    else:
        main()
