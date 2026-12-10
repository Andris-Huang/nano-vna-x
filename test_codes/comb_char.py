"""Characterize the LO comb generator (LNA -> BPF+SRD -> splitter -> mixer LO) by mixing it with a clean RF tone.

For each LO (input) frequency f_LO:
    RF = 1*f_LO - offset  -> IF at offset from comb H1, read peak power on FieldFox SA
    RF = 2*f_LO - offset  -> IF at offset from comb H2, read peak power on FieldFox SA
Sources: N5181A .12 = LO (comb input, P_LO), E4438C .10 = RF (P_RF, straight into the mixer RF port).
Both generators and the SA settings are restored afterwards; RF/LO outputs end OFF unless they were on.

usage: python test_codes/comb_char.py [--fstart 2.4e9] [--fstop 2.5e9] [--nf 101] [--p-lo -3] [--p-rf 15]
                                      [--offset 10e6] [--span 100e3] [--rbw 1e3] [--name comb_char] [--nf-test N]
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

import bench_v2
from bench_v2 import Gen, SRC_IP, RF_IP, LO_IP
from ff_s2p import BoundFieldFox

FF_IP = "169.254.1.13"
CAP = {"rf": 15.0, "lo": 3.0}   # this bench: RF goes straight to the mixer RF port (user asked +15 dBm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fstart", type=float, default=2.4e9)
    ap.add_argument("--fstop", type=float, default=2.5e9)
    ap.add_argument("--nf", type=int, default=101)
    ap.add_argument("--p-lo", type=float, default=-3.0)
    ap.add_argument("--p-rf", type=float, default=15.0)
    ap.add_argument("--offset", type=float, default=10e6)
    ap.add_argument("--span", type=float, default=100e3)
    ap.add_argument("--rbw", type=float, default=1e3)
    ap.add_argument("--points", type=int, default=201)
    ap.add_argument("--settle", type=float, default=0.05)
    ap.add_argument("--name", default="comb_char")
    a = ap.parse_args()
    bench_v2.MAX_DBM.update(CAP)
    if a.p_rf > CAP["rf"] or a.p_lo > CAP["lo"]:
        raise SystemExit(f"power above cap {CAP}")
    F = np.linspace(a.fstart, a.fstop, a.nf)
    HARM = (1, 2)

    rf, lo = Gen("rf", RF_IP, SRC_IP), Gen("lo", LO_IP, SRC_IP)
    rprev, lprev = rf.state(), lo.state()
    ff = BoundFieldFox(FF_IP, SRC_IP)
    ff.write("*CLS")
    if ff.query("INST:SEL?").strip('"') != "SA":
        raise SystemExit("FieldFox is not in SA mode")
    sa_q = [("cent", "SENS:FREQ:CENT?"), ("span", "SENS:FREQ:SPAN?"), ("points", "SENS:SWE:POIN?"),
            ("rbw", "SENS:BAND:RES?"), ("rbw_auto", "SENS:BAND:RES:AUTO?"), ("cont", "INIT:CONT?")]
    sprev = {k: ff.query(q) for k, q in sa_q}
    ff.write("INIT:CONT 0"); ff.write("FORM:DATA ASC,0")
    ff.write("SENS:BAND:RES:AUTO 0"); ff.write(f"SENS:BAND:RES {a.rbw}")
    ff.write(f"SENS:SWE:POIN {a.points}")
    ff.write(f"SENS:FREQ:CENT {a.offset:.1f}"); ff.write(f"SENS:FREQ:SPAN {a.span:.1f}")
    ff.query("*OPC?")

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "comb")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    P = np.full((a.nf, len(HARM)), np.nan)    # peak dBm at offset
    FO = np.full((a.nf, len(HARM)), np.nan)   # peak freq - offset (Hz)
    FL = np.full((a.nf, len(HARM)), np.nan)   # median of trace (floor)
    meta = dict(time=now.isoformat(timespec="seconds"),
                chain="N5181A .12 (LO, comb input) -> LNA ZX60-123LN-S+ -> BPF+SRD -> ZC4PD-153-S+ -> mixer LO; "
                      "E4438C .10 (RF = n*f_LO - offset) -> mixer RF; mixer IF -> FieldFox SA",
                args=vars(a), rf_prev=rprev, lo_prev=lprev, sa_prev=sprev, sa_atten=ff.query("SENS:POW:RF:ATT?"),
                sa_atten_auto=ff.query("SENS:POW:RF:ATT:AUTO?"))

    def save():
        np.savez(base + ".npz", f_lo=F, harm=np.array(HARM), p_if=P, f_off=FO, floor=FL, p_rf=a.p_rf, p_lo=a.p_lo,
                 offset=a.offset)
        json.dump(meta, open(base + "_meta.json", "w"), indent=2)

    t0 = time.time()
    try:
        lo.set_power(a.p_lo); rf.set_power(a.p_rf)
        lo.set_freq(F[0]); rf.set_freq(F[0] - a.offset)
        lo.output(True); rf.output(True)
        for j, f in enumerate(F):
            lo.set_freq(f)
            for k, n in enumerate(HARM):
                rf.set_freq(n * f - a.offset)
                time.sleep(a.settle)
                ff.write("INIT"); ff.query("*OPC?", timeout=60)
                tr = np.array(ff.query("TRAC1:DATA?", timeout=30).split(","), float)
                i = int(tr.argmax())
                P[j, k], FL[j, k] = tr[i], np.median(tr)
                FO[j, k] = (i / (len(tr) - 1) - 0.5) * a.span
            if j % 10 == 0 or j == a.nf - 1:
                print(f"{j+1}/{a.nf} f_LO {f/1e9:.3f} GHz: H1 {P[j,0]:+.1f} dBm, H2 {P[j,1]:+.1f} dBm "
                      f"(floor {FL[j,0]:.0f}/{FL[j,1]:.0f}) {time.time()-t0:.0f} s", flush=True)
                save()
    finally:
        rf.output(False); lo.output(False)
        meta["errors"] = {"rf": rf.errors(), "lo": lo.errors(), "sa": ff.errors()}
        rf.restore(rprev); lo.restore(lprev)
        meta["rf_restored"], meta["lo_restored"] = rf.state(), lo.state()
        ff.write(f"SENS:BAND:RES {sprev['rbw']}"); ff.write(f"SENS:BAND:RES:AUTO {sprev['rbw_auto']}")
        ff.write(f"SENS:SWE:POIN {sprev['points']}")
        ff.write(f"SENS:FREQ:CENT {sprev['cent']}"); ff.write(f"SENS:FREQ:SPAN {sprev['span']}")
        ff.write(f"INIT:CONT {sprev['cont']}")
        meta["errors"]["sa_restore"] = ff.errors()
        meta["elapsed_s"] = round(time.time() - t0, 1)
        save()
        rf.close(); lo.close(); ff.close()
    plot(base + ".npz")
    print(f"done in {time.time()-t0:.0f} s; sources off and restored; errors {meta['errors']}")


def plot(path):
    d = np.load(path)
    f = d["f_lo"] / 1e9
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for k, (n, c) in enumerate(zip(d["harm"], ("C0", "C3"))):
        # figure naming is swapped vs the code: comb-input source = "RF", clean mixing tone = "LO"
        lab = "fundamental (LO = f_in − offset)" if n == 1 else f"H{n} (LO = {n}·f_in − offset)"
        ax.plot(f, d["p_if"][:, k], "-", color=c, lw=1.6, label=lab)
        ax.plot(f, d["floor"][:, k], ":", color=c, lw=0.8, alpha=0.6)
    ax.set(xlabel="input frequency f_in = f_RF (GHz)",
           ylabel=f"IF power at {float(d['offset'])/1e6:.0f} MHz (dBm)",
           title=f"comb generator: mixed-down H1/H2   (P_RF {float(d['p_lo']):.0f} dBm, P_LO {float(d['p_rf']):+.0f} dBm)"
                 f"   — {os.path.basename(path)}")
    ax.grid(alpha=0.3); ax.legend(title="dotted: trace median (floor)", fontsize=9)
    out = os.path.splitext(path)[0] + ".png"
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--replot":
        plot(_sys.argv[2])
    else:
        main()
