"""Mixer characterization: IF power on the FieldFox SA vs LO power, RF power and RF frequency.

    RF : N5181A MXG  169.254.1.11  (f_RF, P_RF)
    LO : E4438C ESG  169.254.1.10  (f_LO = f_RF + offset, P_LO)
    IF : FieldFox N9918B SA mode, 169.254.1.13, center = offset, span = 25 kHz

Loop order: LO power (outer) -> RF power -> RF frequency (inner). One "sweep" = all RF
frequencies at one (P_LO, P_RF) pair.

IF power = peak of the SA trace within +-IF_WIN of the offset frequency (also the bin
nearest the offset is stored). Full SA traces go to the .npz.

    python mixer_sweep.py --first-only        # one sweep at the lowest LO and RF power, then plot
    python mixer_sweep.py                     # the full grid (20 LO x 40 RF x 21 f by default)
    python mixer_sweep.py --dry-run           # print the plan only

Outputs in data/<MMDDYYYY>/mixer/: mixer_<tag>_<HHMMSS>.csv (one row per point, written as it
goes), .npz (traces + grid), _meta.json, .png. Ctrl+C keeps what was taken so far.
Both generator outputs are turned off at the end (also on error / Ctrl+C).
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, csv, json, os, socket, time
from datetime import datetime

import numpy as np
from tqdm import tqdm

from siggen import SignalGenerator

RF_RES = "TCPIP0::169.254.1.11::5025::SOCKET"   # N5181A MXG
LO_RES = "TCPIP0::169.254.1.10::5025::SOCKET"   # E4438C ESG
FF_ADDR = ("169.254.1.13", 5025)
IF_WIN = 1e3          # Hz, half-width of the peak search window around the offset
SA_REF_DBM = 10.0     # SA reference level
SA_ATT_DB = 20        # fixed SA input attenuation (no auto-ranging between points)


class FieldFoxSA:
    def __init__(self, center, span, addr=FF_ADDR):
        self.s = socket.create_connection(addr, timeout=5)
        self.s.settimeout(30)
        self.f = self.s.makefile("rb")
        self.write("*CLS")
        self.idn = self.query("*IDN?")
        self.write("INST:SEL 'SA'")
        self.query("*OPC?")
        self.write(f"SENS:FREQ:CENT {center}")
        self.write(f"SENS:FREQ:SPAN {span}")
        self.write("SENS:POW:RF:ATT:AUTO 0")
        self.write(f"SENS:POW:RF:ATT {SA_ATT_DB}")
        self.write(f"DISP:WIND:TRAC:Y:RLEV {SA_REF_DBM}")
        self.write("TRAC1:TYPE CLRW")
        self.write("INIT:CONT 0")
        self.write("FORM:DATA ASC,0")
        self.query("*OPC?")
        self.settings = {k: self.query(q) for k, q in [
            ("start_Hz", "SENS:FREQ:STAR?"), ("stop_Hz", "SENS:FREQ:STOP?"),
            ("rbw_Hz", "SENS:BAND:RES?"), ("vbw_Hz", "SENS:BAND:VID?"),
            ("points", "SENS:SWE:POIN?"), ("atten_dB", "SENS:POW:RF:ATT?"),
            ("ref_dBm", "DISP:WIND:TRAC:Y:RLEV?"), ("detector", "SENS:DET:FUNC?")]}
        n = int(self.settings["points"])
        self.freqs = np.linspace(float(self.settings["start_Hz"]), float(self.settings["stop_Hz"]), n)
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

    def trace(self):
        self.write("INIT")
        self.query("*OPC?")
        return np.array(self.query("TRAC1:DATA?").split(","), float)

    def close(self):
        try:
            self.write("INIT:CONT 1")
        finally:
            self.s.close()


def grid(a):
    p_lo = np.linspace(a.lo_start, a.lo_stop, a.lo_n)
    p_rf = np.linspace(a.rf_start, a.rf_stop, a.rf_n)
    f_rf = np.arange(a.f_start, a.f_stop + a.f_step / 2, a.f_step)
    if a.first_only:
        p_lo, p_rf = p_lo[:1], p_rf[:1]
    return p_lo, p_rf, f_rf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo-start", type=float, default=3.0)
    ap.add_argument("--lo-stop", type=float, default=10.0)
    ap.add_argument("--lo-n", type=int, default=20)
    ap.add_argument("--rf-start", type=float, default=-10.0)
    ap.add_argument("--rf-stop", type=float, default=14.0)
    ap.add_argument("--rf-n", type=int, default=40)
    ap.add_argument("--f-start", type=float, default=1e9)
    ap.add_argument("--f-stop", type=float, default=3e9)
    ap.add_argument("--f-step", type=float, default=100e6)
    ap.add_argument("--offset", type=float, default=25e3, help="f_LO - f_RF = IF (Hz)")
    ap.add_argument("--span", type=float, default=25e3, help="SA span (Hz)")
    ap.add_argument("--settle", type=float, default=0.02, help="extra wait after setting the generators (s)")
    ap.add_argument("--first-only", action="store_true", help="only the lowest LO and RF power")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    p_lo, p_rf, f_rf = grid(a)
    n = len(p_lo) * len(p_rf) * len(f_rf)
    print(f"LO {p_lo[0]:+.2f}..{p_lo[-1]:+.2f} dBm ({len(p_lo)}), RF {p_rf[0]:+.2f}..{p_rf[-1]:+.2f} dBm "
          f"({len(p_rf)}), f_RF {f_rf[0]/1e9:.2f}..{f_rf[-1]/1e9:.2f} GHz ({len(f_rf)}), offset {a.offset/1e3:g} kHz "
          f"-> {n} points")
    if a.dry_run:
        return

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "mixer")
    os.makedirs(outdir, exist_ok=True)
    tag = "first" if a.first_only else "full"
    base = os.path.join(outdir, f"mixer_{tag}_{now.strftime('%H%M%S')}")

    sa = FieldFoxSA(a.offset, a.span)
    rf = SignalGenerator(RF_RES)
    lo = SignalGenerator(LO_RES)
    print("RF:", rf.idn, "\nLO:", lo.idn, "\nSA:", sa.idn, sa.settings)
    win = np.abs(sa.freqs - a.offset) <= IF_WIN
    i0 = int(np.argmin(np.abs(sa.freqs - a.offset)))

    rows, traces = [], []
    fh = open(base + ".csv", "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(["lo_dBm", "rf_dBm", "f_rf_Hz", "f_lo_Hz", "if_peak_dBm", "if_peak_Hz",
                 "if_at_offset_dBm", "conv_gain_dB", "t_s"])
    status = "complete"
    t_start = time.time()
    try:
        lo.set_power(p_lo[0]); rf.set_power(p_rf[0])
        lo.set_frequency(f_rf[0] + a.offset); rf.set_frequency(f_rf[0])
        lo.set_output(True); rf.set_output(True)
        with tqdm(total=n, unit="pt", dynamic_ncols=True) as bar:
            for plo in p_lo:
                lo.set_power(plo)
                for prf in p_rf:
                    rf.set_power(prf)
                    for f in f_rf:
                        flo = lo.set_frequency(f + a.offset)
                        frf = rf.set_frequency(f)
                        time.sleep(a.settle)
                        tr = sa.trace()
                        k = np.flatnonzero(win)[np.argmax(tr[win])]
                        row = [plo, prf, frf, flo, tr[k], sa.freqs[k], tr[i0], tr[k] - prf,
                               round(time.time() - t_start, 3)]
                        wr.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
                        rows.append(row); traces.append(tr)
                        bar.set_postfix_str(f"LO {plo:+.1f} RF {prf:+.1f} f {f/1e9:.1f}G IF {tr[k]:+.1f} dBm")
                        bar.update(1)
                    fh.flush()
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted - saving what was taken.")
    except Exception as e:
        status = f"error: {e!r}"
        print("\nERROR:", e)
    finally:
        for g in (rf, lo):
            try:
                g.set_output(False)
            except Exception as e:
                print("could not turn output off:", g.name, e)
        rf.close(); lo.close(); sa.close(); fh.close()

    R = np.array(rows) if rows else np.zeros((0, 9))
    np.savez_compressed(base + ".npz", rows=R, traces=np.array(traces), sa_freqs=sa.freqs,
                        p_lo=p_lo, p_rf=p_rf, f_rf=f_rf,
                        columns=np.array(["lo_dBm", "rf_dBm", "f_rf_Hz", "f_lo_Hz", "if_peak_dBm",
                                          "if_peak_Hz", "if_at_offset_dBm", "conv_gain_dB", "t_s"]))
    meta = dict(time=now.isoformat(timespec="seconds"), status=status, points_taken=len(rows), points_planned=n,
                elapsed_s=round(time.time() - t_start, 1), offset_Hz=a.offset, if_window_Hz=IF_WIN,
                rf=dict(resource=RF_RES), lo=dict(resource=LO_RES, f="f_RF + offset"),
                sa=dict(idn=sa.idn, **sa.settings), grid=dict(p_lo=p_lo.tolist(), p_rf=p_rf.tolist(),
                                                              f_rf=f_rf.tolist()),
                settle_s=a.settle)
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{status}: {len(rows)}/{n} points in {meta['elapsed_s']} s -> {base}.csv/.npz")

    if len(rows):
        plot(base, R, np.array(traces), sa.freqs, a.offset)


def plot(base, R, traces, sa_f, offset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    for (plo, prf) in sorted({(r[0], r[1]) for r in R})[:8]:
        m = (R[:, 0] == plo) & (R[:, 1] == prf)
        ax.plot(R[m, 2] / 1e9, R[m, 4], "o-", ms=4, label=f"LO {plo:+.1f}, RF {prf:+.1f} dBm")
    ax.set_xlabel("f_RF (GHz)"); ax.set_ylabel(f"IF power @ {offset/1e3:g} kHz (dBm)")
    ax2 = ax.twinx()
    m = (R[:, 0] == R[0, 0]) & (R[:, 1] == R[0, 1])
    ax2.plot(R[m, 2] / 1e9, R[m, 7], "k--", lw=.8, alpha=.6)
    ax2.set_ylabel("conversion gain (dB), dashed")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax = axs[1]
    m = (R[:, 0] == R[0, 0]) & (R[:, 1] == R[0, 1])
    idx = np.flatnonzero(m)
    cmap = plt.get_cmap("viridis")
    for j, i in enumerate(idx):
        ax.plot(sa_f / 1e3, traces[i], lw=.7, color=cmap(j / max(len(idx) - 1, 1)),
                label=f"{R[i, 2]/1e9:.1f} GHz" if j in (0, len(idx) // 2, len(idx) - 1) else None)
    ax.set_xlabel("kHz"); ax.set_ylabel("dBm"); ax.set_title("SA traces (first LO/RF power pair)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(base + ".png", dpi=120)
    print("plot", base + ".png")


if __name__ == "__main__":
    main()
