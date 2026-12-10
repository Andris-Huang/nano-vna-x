"""Read-only snapshot: the FieldFox's current SA trace as displayed, plus every signal generator's state.

Usage: python src/instruments/ff_snapshot.py [--name hmix_srd]
Changes no instrument setting (it only sets the ASCII data format for the trace read).
Saves data/<MMDDYYYY>/fieldfox_sa/<name>_<HHMMSS>.csv/_meta.json/.png
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, sys
from datetime import datetime
import socket
import numpy as np
from ff_s2p import BoundFieldFox
from siggen import GENERATORS

ap = argparse.ArgumentParser(); ap.add_argument("--name", default="snapshot"); a = ap.parse_args()

gens = {}
# raw sockets bound to the instrument LAN (Tailscale otherwise steals the 169.254 route)
for name, res in GENERATORS.items():
    ip = res.split("::")[1]
    try:
        sk = socket.create_connection((ip, 5025), timeout=3, source_address=("169.254.105.229", 0))
        fh = sk.makefile("rb")
        def gq(c):
            sk.sendall((c + chr(10)).encode()); return fh.readline().decode().strip()
        gens[name] = dict(ip=ip, idn=gq("*IDN?"), freq_Hz=float(gq("FREQ?")), pow_dBm=float(gq("POW?")),
                          outp=gq("OUTP?") in ("1", "ON"))
        sk.close()
    except Exception as e:
        gens[name] = dict(ip=ip, error=str(e))
    print(name, gens[name])

ff = BoundFieldFox("169.254.1.13", "169.254.105.229", timeout=30)
q = lambda c: ff.query(c).strip()
st = dict(mode=q("INST:SEL?"), start=float(q("SENS:FREQ:STAR?")), stop=float(q("SENS:FREQ:STOP?")),
          rbw=float(q("SENS:BAND:RES?")), atten=q("SENS:POW:RF:ATT?"), ref=q("DISP:WIND:TRAC:Y:RLEV?"),
          cont=q("INIT:CONT?"))
ff.write("FORM:DATA ASC,0")
p = np.array(q("TRAC1:DATA?").split(","), float)
ff.close()
f = np.linspace(st["start"], st["stop"], len(p))
print("FieldFox", st, f"{len(p)} pts")
# list peaks above the floor
floor = np.median(p)
pk = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] > floor + 10]
pk = sorted(pk, key=lambda i: -p[i])[:25]
for i in sorted(pk):
    print(f"  peak {f[i]/1e6:12.4f} MHz  {p[i]:+7.2f} dBm")
print(f"floor (median) {floor:.1f} dBm")

now = datetime.now()
outdir = os.path.join("data", now.strftime("%m%d%Y"), "fieldfox_sa"); os.makedirs(outdir, exist_ok=True)
base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
np.savetxt(base + ".csv", np.column_stack([f, p]), delimiter=",", header="freq_Hz,power_dBm", comments="", fmt="%.6f")
json.dump(dict(time=now.isoformat(timespec="seconds"), fieldfox=st, generators=gens,
               peaks=[dict(f_Hz=f[i], p_dBm=p[i]) for i in sorted(pk)], floor_dBm=floor),
          open(base + "_meta.json", "w"), indent=2)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 5))
sc, unit = (1e6, "MHz") if st["stop"] < 1e9 else (1e9, "GHz")
ax.plot(f / sc, p, lw=.7)
for i in sorted(pk)[:12]:
    ax.annotate(f"{f[i]/sc:.4f}\n{p[i]:+.1f}", (f[i] / sc, p[i]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
on = ", ".join(f"{k} {v['freq_Hz']/1e6:.4f} MHz {v['pow_dBm']:+.1f} dBm" for k, v in gens.items() if v.get("outp"))
ax.set_title(f"{a.name}: FieldFox SA snapshot (RBW {st['rbw']/1e3:g} kHz, atten {st['atten']} dB)\nON: {on}", fontsize=9)
ax.set_xlabel(unit); ax.set_ylabel("dBm"); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(base + ".png", dpi=120)
print("saved", base + ".csv/.png/_meta.json")
