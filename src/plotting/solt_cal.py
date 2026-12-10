"""Software SOLT (12-term) / SOLR (8-term, unknown reciprocal thru) calibration for the FieldFox 2-port sweep (ff_s2p.measure).

Raw standards are swept on the same grid as the DUT (default 30 kHz-10 GHz, 2 GHz windows x 401).
Whatever correction the FieldFox itself applies is folded into the error terms, so it only has to
stay the same between the cal and the DUT sweeps (same cables, power, IFBW, grid).

  python src/plotting/solt_cal.py measure open1      # open on port 1   (also: short1 load1 open2 short2 load2)
  python src/plotting/solt_cal.py measure thru       # port 1 <-> port 2
  python src/plotting/solt_cal.py measure load       # optional: loads on BOTH ports -> isolation terms
  python src/plotting/solt_cal.py measure dut --name bpf
  python src/plotting/solt_cal.py solve  [--method solt|solr] [--kit configs/calkit_x.json]
  python src/plotting/solt_cal.py apply  <raw.s2p>   # writes <raw>_cal.s2p + png

SOLR: the thru only has to be reciprocal (S21 = S12); its length/loss need not be known. It uses the
8-term model, i.e. it assumes the data are already switch-term corrected. The FieldFox's raw
receivers are not phase coherent between traces (checked 12/07), so switch terms can't be measured;
SOLR is valid here because the FieldFox's own S-parameters are already corrected at its test ports
(factory CalReady), leaving only the passive cables as error boxes. `solve` prints the SOLT-derived
e22(fwd) vs e22r and e11r vs e11, which agree when that assumption holds.
The sign of the sqrt in the thru tracking is chosen so the recovered thru has Re(S21) > 0 at the
lowest frequency, then tracked by continuity (needs < ~90 deg of thru phase per frequency step).

Files live in data/<MMDDYYYY>/solt_cal/ (override with --dir). The latest file per standard is used.

Kit JSON (all optional; missing = ideal standard, flush thru):
  {"open":  {"C0": fF, "C1": 1e-27 F/Hz, "C2": 1e-36 F/Hz^2, "C3": 1e-45 F/Hz^3, "delay_ps": 0, "Z0": 50},
   "short": {"L0": pH, "L1": 1e-24 H/Hz, "L2": 1e-33, "L3": 1e-42, "delay_ps": 0, "Z0": 50},
   "load":  {},
   "thru":  {"delay_ps": 0}}
Units follow Keysight cal-kit tables: C0 in 1e-15 F, C1 1e-27 F/Hz, C2 1e-36, C3 1e-45;
L0 in 1e-12 H, L1 1e-24, L2 1e-33, L3 1e-42. Offset loss is ignored.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, glob, json, os, sys
from datetime import datetime

import numpy as np

from ff_s2p import measure, save_s2p, load_s2p, plot_s2p, PARAMS
from ff_sweep import windows

STANDARDS = ["open1", "short1", "load1", "open2", "short2", "load2", "thru", "load", "dut"]
Z0 = 50.0


# ---------------------------------------------------------------- standard models
def gamma_open(f, k):
    w = 2 * np.pi * f
    C = (k.get("C0", 0) * 1e-15 + k.get("C1", 0) * 1e-27 * f + k.get("C2", 0) * 1e-36 * f**2
         + k.get("C3", 0) * 1e-45 * f**3)
    z0 = k.get("Z0", Z0)
    g = (1 - 1j * w * C * z0) / (1 + 1j * w * C * z0)
    return g * np.exp(-2j * w * k.get("delay_ps", 0) * 1e-12)


def gamma_short(f, k):
    w = 2 * np.pi * f
    L = (k.get("L0", 0) * 1e-12 + k.get("L1", 0) * 1e-24 * f + k.get("L2", 0) * 1e-33 * f**2
         + k.get("L3", 0) * 1e-42 * f**3)
    z0 = k.get("Z0", Z0)
    g = (1j * w * L - z0) / (1j * w * L + z0)
    return g * np.exp(-2j * w * k.get("delay_ps", 0) * 1e-12)


# ---------------------------------------------------------------- error model
def one_port(gm, ga):
    """gm, ga: (N,3) measured / actual for 3 standards. Returns e00, e11, e10e01 (each (N,))."""
    N = gm.shape[0]
    e = np.empty((N, 3), complex)
    for i in range(N):
        A = np.column_stack([np.ones(3), ga[i] * gm[i], -ga[i]])
        e[i] = np.linalg.solve(A, gm[i])           # [e00, e11, delta]
    e00, e11, delta = e.T
    return e00, e11, e00 * e11 - delta


def solve(cal, f, kit):
    go, gs = gamma_open(f, kit.get("open", {})), gamma_short(f, kit.get("short", {}))
    gl = np.zeros_like(go)
    ga = np.column_stack([go, gs, gl])
    tau = kit.get("thru", {}).get("delay_ps", 0) * 1e-12
    T = np.exp(-2j * np.pi * f * tau)              # matched lossless thru: S21 = S12 = T

    # forward (port 1 driven)
    e00, e11, e10e01 = one_port(np.column_stack([cal["open1"][:, 0], cal["short1"][:, 0],
                                                 cal["load1"][:, 0]]), ga)
    # reverse (port 2 driven)
    e33r, e22r, e23e32r = one_port(np.column_stack([cal["open2"][:, 3], cal["short2"][:, 3],
                                                    cal["load2"][:, 3]]), ga)
    th = cal["thru"]
    iso = cal.get("load")
    e30 = iso[:, 1] if iso is not None else np.zeros_like(e00)
    e03r = iso[:, 2] if iso is not None else np.zeros_like(e00)

    # forward load match e22 and transmission tracking e10e32
    g1 = (th[:, 0] - e00) / (e10e01 + e11 * (th[:, 0] - e00))   # actual Gamma at port-1 plane
    e22 = g1 / (T * T)
    e10e32 = (th[:, 1] - e30) * (1 - e11 * e22 * T * T) / T
    # reverse load match e11r and tracking e23e01r
    g2 = (th[:, 3] - e33r) / (e23e32r + e22r * (th[:, 3] - e33r))
    e11r = g2 / (T * T)
    e23e01r = (th[:, 2] - e03r) * (1 - e22r * e11r * T * T) / T

    return dict(e00=e00, e11=e11, e10e01=e10e01, e22=e22, e10e32=e10e32, e30=e30,
                e33r=e33r, e22r=e22r, e23e32r=e23e32r, e11r=e11r, e23e01r=e23e01r, e03r=e03r)


def solve_solr(cal, f, kit):
    """8-term SOLR with an unknown reciprocal thru. Returns 12-term-style dict for correct()."""
    go, gs = gamma_open(f, kit.get("open", {})), gamma_short(f, kit.get("short", {}))
    ga = np.column_stack([go, gs, np.zeros_like(go)])
    e00, e11, e10e01 = one_port(np.column_stack([cal["open1"][:, 0], cal["short1"][:, 0],
                                                 cal["load1"][:, 0]]), ga)
    e33, e22, e23e32 = one_port(np.column_stack([cal["open2"][:, 3], cal["short2"][:, 3],
                                                 cal["load2"][:, 3]]), ga)
    th = cal["thru"]
    iso = cal.get("load")
    e30 = iso[:, 1] if iso is not None else np.zeros_like(e00)
    e03 = iso[:, 2] if iso is not None else np.zeros_like(e00)
    t = np.sqrt(e10e01 * e23e32 * (th[:, 1] - e30) / (th[:, 2] - e03))   # e10e32 up to sign
    for i in range(1, len(t)):                                           # continuity
        if abs(t[i] + t[i - 1]) < abs(t[i] - t[i - 1]):
            t[i] = -t[i]
    e = dict(e00=e00, e11=e11, e10e01=e10e01, e22=e22, e10e32=t, e30=e30,
             e33r=e33, e22r=e22, e23e32r=e23e32, e11r=e11, e23e01r=e10e01 * e23e32 / t, e03r=e03)
    if correct(th[:1], {k: v[:1] for k, v in e.items()})[0, 1].real < 0:  # thru ~ 0 deg at f_min
        e["e10e32"], e["e23e01r"] = -e["e10e32"], -e["e23e01r"]
    return e


def correct(Sm, e):
    n11 = (Sm[:, 0] - e["e00"]) / e["e10e01"]
    n21 = (Sm[:, 1] - e["e30"]) / e["e10e32"]
    n12 = (Sm[:, 2] - e["e03r"]) / e["e23e01r"]
    n22 = (Sm[:, 3] - e["e33r"]) / e["e23e32r"]
    D = (1 + n11 * e["e11"]) * (1 + n22 * e["e22r"]) - n21 * n12 * e["e22"] * e["e11r"]
    s11 = (n11 * (1 + n22 * e["e22r"]) - e["e22"] * n21 * n12) / D
    s21 = n21 * (1 + n22 * (e["e22r"] - e["e22"])) / D
    s12 = n12 * (1 + n11 * (e["e11"] - e["e11r"])) / D
    s22 = (n22 * (1 + n11 * e["e11"]) - e["e11r"] * n21 * n12) / D
    return np.column_stack([s11, s21, s12, s22])


# ---------------------------------------------------------------- file helpers
def latest(d, std):
    fs = sorted(glob.glob(os.path.join(d, f"{std}_[0-9]*.s2p")))
    return fs[-1] if fs else None


def load_cal(d):
    cal, f0, files, settings = {}, None, {}, {}
    for std in ["open1", "short1", "load1", "open2", "short2", "load2", "thru", "load"]:
        p = latest(d, std)
        if p is None:
            continue
        f, S = load_s2p(p)
        if f0 is not None and not np.allclose(f, f0):
            raise RuntimeError(f"{p}: frequency grid differs from the other standards")
        f0 = f
        cal[std], files[std] = S, os.path.basename(p)
        m = p[:-4] + "_meta.json"
        if os.path.exists(m):
            st = json.load(open(m))["settings"]
            settings[std] = (st["power_dBm"], st["ifbw_Hz"], st["avg"])
    missing = [s for s in ["open1", "short1", "load1", "open2", "short2", "load2", "thru"] if s not in cal]
    if missing:
        raise SystemExit(f"missing standards in {d}: {', '.join(missing)}")
    if len(set(settings.values())) > 1:
        print("WARNING: power/IFBW/avg differ between standards:", settings)
    return f0, cal, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "solve", "apply"])
    ap.add_argument("arg", nargs="?", help="standard name (measure) or raw .s2p path (apply)")
    ap.add_argument("--dir", default=os.path.join("data", datetime.now().strftime("%m%d%Y"), "solt_cal"))
    ap.add_argument("--name", default=None, help="file name for 'measure dut'")
    ap.add_argument("--method", choices=["solt", "solr"], default="solt")
    ap.add_argument("--kit", default=None, help="cal-kit JSON (default: ideal standards)")
    ap.add_argument("--start", type=float, default=30e3)
    ap.add_argument("--stop", type=float, default=10e9)
    ap.add_argument("--slice", type=float, default=2e9)
    ap.add_argument("--points", type=int, default=401)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)

    if a.cmd == "measure":
        if a.arg not in STANDARDS:
            raise SystemExit(f"standard must be one of {STANDARDS}")
        name = a.name if a.arg == "dut" and a.name else a.arg
        f, S, meta = measure(start=a.start, stop=a.stop, slice_=a.slice, points=a.points)
        st = meta["settings"]
        base = os.path.join(a.dir, f"{name}_{datetime.now().strftime('%H%M%S')}")
        save_s2p(base + ".s2p", f, S, [f"RAW {a.arg}  FieldFox {meta['idn']}",
                 f"{meta['time']}  {meta['n_windows']} x {a.points} pts, {st['power_dBm']:+.1f} dBm, "
                 f"IFBW {st['ifbw_Hz']:g} Hz, avg {st['avg']}"])
        json.dump(meta, open(base + "_meta.json", "w"), indent=2)
        db = 20 * np.log10(np.abs(S) + 1e-30)
        print(f"{a.arg}: {len(f)} pts in {meta['total_s']:.1f} s, errors: {meta['errors'] or 'none'}")
        for j, p in enumerate(PARAMS):
            print(f"  |{p}| {db[:, j].min():+7.2f} .. {db[:, j].max():+7.2f} dB")
        print("saved", base + ".s2p")

    elif a.cmd == "solve":
        f, cal, files = load_cal(a.dir)
        kit = json.load(open(a.kit)) if a.kit else {}
        e = (solve if a.method == "solt" else solve_solr)(cal, f, kit)
        np.savez(os.path.join(a.dir, "error_terms.npz"), f=f, **e)
        json.dump(dict(method=a.method, files=files, kit=a.kit or "ideal", kit_values=kit,
                       isolation="load" in cal, time=datetime.now().isoformat(timespec="seconds")),
                  open(os.path.join(a.dir, "error_terms_meta.json"), "w"), indent=2)
        db = lambda x: 20 * np.log10(np.abs(x) + 1e-30)
        print(f"{a.method.upper()} from", files, "| kit:", a.kit or "ideal", "| isolation:", "load" in cal)
        tc = correct(cal["thru"], e)
        ph = np.degrees(np.unwrap(np.angle(tc[:, 1])))
        print(f"corrected thru: |S21| {db(tc[:, 1]).min():+.3f}..{db(tc[:, 1]).max():+.3f} dB, "
              f"|S11| max {db(tc[:, 0]).max():.1f} dB, |S22| max {db(tc[:, 3]).max():.1f} dB, "
              f"S21-S12 max {np.abs(tc[:, 1] - tc[:, 2]).max():.2g}, "
              f"delay {-np.polyfit(f, np.radians(ph), 1)[0] / 2 / np.pi * 1e12:.1f} ps")
        es = solve(cal, f, kit)   # 8-term consistency check (meaningful when the thru is flush)
        print(f"8-term check (SOLT terms, flush thru): |e22-e22r| max {db(es['e22'] - es['e22r']).max():.1f} dB, "
              f"|e11r-e11| max {db(es['e11r'] - es['e11']).max():.1f} dB")
        for k in ["e00", "e11", "e22", "e33r", "e22r", "e11r"]:
            print(f"  {k:6s} |.| max {db(e[k]).max():+6.1f} dB")
        for k in ["e10e01", "e23e32r", "e10e32", "e23e01r"]:
            print(f"  {k:8s} {db(e[k]).min():+6.1f} .. {db(e[k]).max():+6.1f} dB")
        print("saved", os.path.join(a.dir, "error_terms.npz"))

    elif a.cmd == "apply":
        d = np.load(os.path.join(a.dir, "error_terms.npz"))
        e = {k: d[k] for k in d.files if k != "f"}
        f, Sm = load_s2p(a.arg)
        if not np.allclose(f, d["f"]):
            raise SystemExit("DUT frequency grid differs from the cal grid")
        Sc = correct(Sm, e)
        base = a.arg[:-4] + "_cal"
        method = json.load(open(os.path.join(a.dir, "error_terms_meta.json")))["method"].upper()
        save_s2p(base + ".s2p", f, Sc, [f"{method}-corrected {os.path.basename(a.arg)} with {a.dir}/error_terms.npz"])
        edges = [lo for lo, _ in windows(a.start, a.stop, a.slice)[1:]]
        plot_s2p(base + ".png", f, Sc, f"{os.path.basename(a.arg)[:-4]} {method}-corrected", edges)
        db21 = 20 * np.log10(np.abs(Sc[:, 1]) + 1e-30)
        i = np.argmax(db21)
        print(f"|S21| peak {db21[i]:+.2f} dB @ {f[i]/1e9:.4f} GHz")
        print("saved", base + ".s2p")
        print("plot ", base + ".png")


if __name__ == "__main__":
    main()
