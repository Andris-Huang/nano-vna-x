"""Amplifier harmonics: fundamental, H2, H3 on the FieldFox SA vs input frequency and power.

    source : E4438C ESG 169.254.1.10 -> amplifier -> 10 dB -> 10 dB -> FieldFox N9918B (SA mode, .13)

For every (f, P_in) point the SA is retuned to n*f (n = 1, 2, 3) with a narrow span and the peak
is read; the noise floor (median of the trace away from the peak) is stored too, and a harmonic
whose peak is < MIN_SNR_DB above it is flagged (snr column) so it isn't mistaken for a level.

Loop order: frequency (outer) -> input power (inner, ascending).
Safety: the amplifier input (= generator setting; cable loss only lowers it) is hard-capped at
MAX_AMP_IN_DBM. The power is set before the output is turned on, and the output is turned off at
the end, on error and on Ctrl+C.

    python amp_harmonics.py --first-only     # 1 GHz, -10 dBm only: plot, and leave the SA showing it live
    python amp_harmonics.py                  # full grid
    python amp_harmonics.py --dry-run

Outputs in data/<MMDDYYYY>/amp/: amp_harm_<tag>_<HHMMSS>.csv / .npz (traces) / _meta.json / .png
Levels are at the SA input; out_*_dBm / gain_dB add --pad back (20 dB default = two pads after the amp).
Source-only check (11/06): python amp_harmonics.py --gen rf --pad 0 --tag src12_harm --atten 30 ...
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, csv, json, os, socket, time
from datetime import datetime

import numpy as np
from tqdm import tqdm

from siggen import SignalGenerator

GEN_RES = "TCPIP0::169.254.1.10::5025::SOCKET"   # E4438C ESG
FF_ADDR = ("169.254.1.13", 5025)
MAX_AMP_IN_DBM = 8.0
PAD_DB = 20.0          # two 10 dB attenuators between amplifier and SA (nominal)
HARMONICS = (1, 2, 3)
MIN_SNR_DB = 10.0


class FieldFoxSA:
    def __init__(self, span, rbw, atten, ref, points, addr=FF_ADDR):
        self.s = socket.create_connection(addr, timeout=5)
        self.s.settimeout(60)
        self.f = self.s.makefile("rb")
        self.span = span
        self.write("*CLS")
        self.idn = self.query("*IDN?")
        self.write("INST:SEL 'SA'")
        self.query("*OPC?")
        self.write(f"SENS:FREQ:SPAN {span}")
        self.write(f"SENS:SWE:POIN {points}")
        self.write("SENS:BAND:RES:AUTO 0")
        self.write(f"SENS:BAND:RES {rbw}")
        self.write("SENS:POW:RF:ATT:AUTO 0")
        self.write(f"SENS:POW:RF:ATT {atten}")
        self.write(f"DISP:WIND:TRAC:Y:RLEV {ref}")
        self.write("TRAC1:TYPE CLRW")
        self.write("INIT:CONT 0")
        self.write("FORM:DATA ASC,0")
        self.query("*OPC?")
        self.settings = {k: self.query(q) for k, q in [
            ("span_Hz", "SENS:FREQ:SPAN?"), ("rbw_Hz", "SENS:BAND:RES?"), ("vbw_Hz", "SENS:BAND:VID?"),
            ("points", "SENS:SWE:POIN?"), ("atten_dB", "SENS:POW:RF:ATT?"),
            ("ref_dBm", "DISP:WIND:TRAC:Y:RLEV?"), ("detector", "SENS:DET:FUNC?")]}
        self.points = int(self.settings["points"])
        errs = self.errors()
        if errs:
            raise RuntimeError(f"FieldFox setup errors: {errs}")

    def write(self, cmd):
        self.s.sendall((cmd + "\n").encode())

    def query(self, cmd):
        self.write(cmd)
        return self.f.readline().decode().strip()

    def errors(self):
        out = []
        for _ in range(20):
            e = self.query("SYST:ERR?")
            if e.startswith(("0", "+0")):
                break
            out.append(e)
        return out

    def measure(self, center):
        """Retune to `center`, single sweep; return (freqs, trace)."""
        self.write(f"SENS:FREQ:CENT {center}")
        self.write("INIT")
        self.query("*OPC?")
        tr = np.array(self.query("TRAC1:DATA?").split(","), float)
        fr = np.linspace(center - self.span / 2, center + self.span / 2, len(tr))
        return fr, tr

    def live_view(self, start, stop, rbw):
        """Leave the SA sweeping continuously over start..stop (for the user to look at)."""
        self.write(f"SENS:FREQ:STAR {start}")
        self.write(f"SENS:FREQ:STOP {stop}")
        self.write(f"SENS:BAND:RES {rbw}")
        self.write("INIT:CONT 1")

    def close(self):
        self.s.close()


def peak_and_floor(fr, tr, excl_hz, expect=None, win_hz=None):
    """Peak (dBm, Hz) and noise floor (median of the trace away from the peak).
    With `expect`/`win_hz` the peak is searched only within +-win_hz of `expect`, so a harmonic
    near the noise can't latch onto a noise spike elsewhere in the span."""
    idx = np.arange(len(tr))
    if expect is not None:
        sel = np.abs(fr - expect) <= win_hz
        if sel.any():
            idx = idx[sel]
    k = int(idx[np.argmax(tr[idx])])
    away = np.abs(fr - fr[k]) > excl_hz
    floor = float(np.median(tr[away])) if away.any() else float("nan")
    return float(tr[k]), float(fr[k]), floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-start", type=float, default=1.0e9)
    ap.add_argument("--f-stop", type=float, default=1.5e9)
    ap.add_argument("--f-step", type=float, default=50e6)
    ap.add_argument("--p-start", type=float, default=-10.0)
    ap.add_argument("--p-stop", type=float, default=0.0)
    ap.add_argument("--p-step", type=float, default=1.0)
    ap.add_argument("--span", type=float, default=100e3)
    ap.add_argument("--rbw", type=float, default=1e3)
    ap.add_argument("--atten", type=int, default=20)
    ap.add_argument("--ref", type=float, default=10.0)
    ap.add_argument("--points", type=int, default=401)
    ap.add_argument("--settle", type=float, default=0.05)
    ap.add_argument("--gen", default=GEN_RES, help="siggen name (lo_offset/lo/rf) or VISA resource")
    ap.add_argument("--pad", type=float, default=PAD_DB, help="dB between source/amp output and SA (added back)")
    ap.add_argument("--tag", default="amp_harm", help="output file prefix")
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    freqs = np.arange(a.f_start, a.f_stop + a.f_step / 2, a.f_step)
    powers = np.arange(a.p_start, a.p_stop + a.p_step / 2, a.p_step)
    if a.first_only:
        freqs, powers = freqs[:1], powers[:1]
    if powers.max() > MAX_AMP_IN_DBM:
        raise SystemExit(f"refusing: requested {powers.max():+.1f} dBm > amplifier input cap {MAX_AMP_IN_DBM:+.1f} dBm")
    n = len(freqs) * len(powers)
    print(f"f {freqs[0]/1e9:.3f}..{freqs[-1]/1e9:.3f} GHz ({len(freqs)}), P_in {powers[0]:+.1f}..{powers[-1]:+.1f} dBm "
          f"({len(powers)}), harmonics {HARMONICS} -> {n} points, {n*len(HARMONICS)} SA sweeps; "
          f"SA span {a.span/1e3:g} kHz, RBW {a.rbw:g} Hz, atten {a.atten} dB; gen {a.gen}, pad {a.pad:g} dB")
    if a.dry_run:
        return

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "amp")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.tag}_{'first' if a.first_only else 'full'}_{now.strftime('%H%M%S')}")

    sa = FieldFoxSA(a.span, a.rbw, a.atten, a.ref, a.points)
    gen = SignalGenerator(a.gen)
    print("gen:", gen.idn, "\nSA:", sa.idn, sa.settings)

    cols = ["f_Hz", "pin_dBm"]
    for h in HARMONICS:
        cols += [f"h{h}_dBm", f"h{h}_freq_Hz", f"h{h}_floor_dBm", f"h{h}_snr_dB"]
    cols += ["h2_dBc", "h3_dBc", "out_h1_dBm", "gain_dB", "t_s"]
    fh = open(base + ".csv", "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(cols)
    rows, traces = [], []
    status = "complete"
    t0 = time.time()
    try:
        # power first (output still off), then frequency, then output on
        assert gen.get_output() is False or gen.set_output(False) is False
        gen.set_power(powers[0])
        gen.set_frequency(freqs[0])
        gen.set_output(True)
        with tqdm(total=n, unit="pt", dynamic_ncols=True) as bar:
            for f in freqs:
                gen.set_power(powers[0])          # drop power before retuning
                fset = gen.set_frequency(f)
                for p in powers:
                    pset = gen.set_power(p)
                    if pset > MAX_AMP_IN_DBM:
                        raise RuntimeError(f"generator reads {pset:+.2f} dBm > cap")
                    time.sleep(a.settle)
                    row = [fset, pset]
                    tr_pt = []
                    delta = 0.0     # measured H1 offset (reference mismatch); harmonics sit at h*(f+delta)
                    for h in HARMONICS:
                        fr, tr = sa.measure(h * f)
                        if h == 1:
                            pk, fpk, floor = peak_and_floor(fr, tr, excl_hz=5 * a.rbw)
                            delta = fpk - f
                        else:
                            pk, fpk, floor = peak_and_floor(fr, tr, excl_hz=5 * a.rbw, expect=h * (f + delta),
                                                            win_hz=max(5 * a.rbw, 300.0))
                        row += [pk, fpk, floor, pk - floor]
                        tr_pt.append(tr)
                    h1, h2, h3 = row[2], row[6], row[10]
                    row += [h2 - h1, h3 - h1, h1 + a.pad, h1 + a.pad - pset, round(time.time() - t0, 3)]
                    wr.writerow([f"{v:.7g}" for v in row])
                    rows.append(row); traces.append(tr_pt)
                    bar.set_postfix_str(f"{f/1e9:.3f}G {p:+.1f}dBm H1 {h1:+.1f} H2 {h2-h1:+.1f}dBc H3 {h3-h1:+.1f}dBc")
                    bar.update(1)
                fh.flush()
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted - saving what was taken.")
    except Exception as e:
        status = f"error: {e!r}"
        print("\nERROR:", e)
    finally:
        fh.close()

    R = np.array(rows) if rows else np.zeros((0, len(cols)))
    np.savez_compressed(base + ".npz", rows=R, columns=np.array(cols), traces=np.array(traces),
                        freqs=freqs, powers=powers, span=a.span)
    meta = dict(time=now.isoformat(timespec="seconds"), status=status, points_taken=len(rows), points_planned=n,
                elapsed_s=round(time.time() - t0, 1), gen=dict(resource=gen.resource, idn=gen.idn),
                max_amp_in_dBm=MAX_AMP_IN_DBM, pad_dB=a.pad, harmonics=list(HARMONICS),
                sa=dict(idn=sa.idn, **sa.settings), grid=dict(f_Hz=freqs.tolist(), pin_dBm=powers.tolist()),
                settle_s=a.settle, min_snr_dB=MIN_SNR_DB)
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    if a.first_only and status == "complete":
        # wide look for the plot, then leave the SA sweeping live with the source still on at the first point
        sa.write("SENS:FREQ:STAR 100e6"); sa.write("SENS:FREQ:STOP 5e9"); sa.write("SENS:BAND:RES 100e3")
        sa.write("INIT"); sa.query("*OPC?")
        wide = np.array(sa.query("TRAC1:DATA?").split(","), float)
        wide_f = np.linspace(100e6, 5e9, len(wide))
        np.savez_compressed(base + "_wide.npz", f=wide_f, trace=wide)
        sa.live_view(0.5e9, 3.5e9 + 0.5e9, 100e3)
        print(f"SA left sweeping live 0.5-4 GHz, RBW 100 kHz; source ON at {freqs[0]/1e9:g} GHz {powers[0]:+.1f} dBm")
        plot_first(base, R, cols, traces, a.span, wide_f, wide)
        gen.close(); sa.close()
    else:
        try:
            gen.set_output(False)
        finally:
            gen.close()
            sa.write("INIT:CONT 1"); sa.close()
        if len(rows):
            plot_full(base, R, cols, freqs, powers)
    print(f"{status}: {len(rows)}/{n} points in {meta['elapsed_s']} s -> {base}.csv")


def plot_first(base, R, cols, traces, span, wide_f, wide):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = dict(zip(cols, R[0]))
    fig = plt.figure(figsize=(14, 7.5))
    ax = fig.add_subplot(2, 1, 1)
    ax.plot(wide_f / 1e9, wide, lw=.7)
    for h in HARMONICS:
        ax.annotate(f"H{h} {r[f'h{h}_dBm']:+.1f} dBm", (h * r["f_Hz"] / 1e9, r[f"h{h}_dBm"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("GHz"); ax.set_ylabel("dBm at SA (RBW 100 kHz)"); ax.grid(alpha=.3)
    ax.set_title(f"Amplifier output, f = {r['f_Hz']/1e9:g} GHz, P_in = {r['pin_dBm']:+.1f} dBm (SA after 20 dB pads)")
    for j, h in enumerate(HARMONICS):
        a = fig.add_subplot(2, 3, 4 + j)
        tr = traces[0][j]
        fr = np.linspace(-span / 2, span / 2, len(tr))
        a.plot(fr / 1e3, tr, lw=.8)
        a.axhline(r[f"h{h}_floor_dBm"], color="gray", ls=":", lw=.8)
        lab = f"{r[f'h{h}_dBm']:+.1f} dBm" + ("" if h == 1 else f", {r[f'h{h}_dBm'] - r['h1_dBm']:+.1f} dBc")
        a.set_title(f"H{h} @ {h*r['f_Hz']/1e9:g} GHz: {lab}\nSNR {r[f'h{h}_snr_dB']:.0f} dB", fontsize=10)
        a.set_xlabel("offset (kHz)"); a.grid(alpha=.3)
        if j == 0:
            a.set_ylabel("dBm (RBW 1 kHz)")
    fig.tight_layout(); fig.savefig(base + ".png", dpi=110)
    print("plot", base + ".png")


def plot_full(base, R, cols, freqs, powers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = {k: i for i, k in enumerate(cols)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cm = plt.get_cmap("viridis")
    for i, f in enumerate(freqs):
        m = R[:, c["f_Hz"]] == f
        if not m.any():
            continue
        col = cm(i / max(len(freqs) - 1, 1))
        ax[0].plot(R[m, c["pin_dBm"]], R[m, c["out_h1_dBm"]], "-", color=col, label=f"{f/1e9:.2f} GHz" if i % 2 == 0 else None)
        ax[1].plot(R[m, c["pin_dBm"]], R[m, c["h2_dBc"]], "-", color=col)
        ax[2].plot(R[m, c["pin_dBm"]], R[m, c["h3_dBc"]], "-", color=col)
    ax[0].set_ylabel("fundamental out (dBm, pads added back)"); ax[1].set_ylabel("H2 (dBc)"); ax[2].set_ylabel("H3 (dBc)")
    for a in ax:
        a.set_xlabel("P_in (dBm, generator)"); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(base + ".png", dpi=110)
    print("plot", base + ".png")


if __name__ == "__main__":
    main()
