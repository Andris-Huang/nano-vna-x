"""Agilent DSO5014A oscilloscope (InfiniiVision 5000) on the instrument LAN: waveform capture + FFT.

The scope only speaks VXI-11 (no raw SCPI socket), and Windows routes 169.254.x out the Tailscale
adapter, so NI-VISA / pyvisa-py cannot reach it. This module has its own minimal VXI-11 client whose
sockets are bound to the instrument-LAN adapter (169.254.105.229), the same fix ff_s2p.py uses.

Usage:
    python src/instruments/scope.py                      # displayed channels, flattop window
    python src/instruments/scope.py --ch 1 2 --window hann --name if_10MHz
    python src/instruments/scope.py --no-digitize        # read the last acquisition, don't re-acquire

Library:
    from scope import Scope, amp_phase_fft
    with Scope() as s:
        s.digitize([1])
        t, v, pre = s.waveform(1)
    f, amp_V, phase_deg = amp_phase_fft(t, v)

FFT conventions (amp_phase_fft):
  * amp_V is the single-sided PEAK amplitude of each sinusoid (V), corrected for the window's coherent
    gain, so a tone a*cos(2 pi f t + phi) reads a. DC reads its mean value.
  * phase_deg is phi of that cosine, referred to t = 0 = the trigger. For a tone that falls between
    bins the error is 360 * df * t_center, where df = (true - bin frequency) and t_center = time of the
    record's centre relative to the trigger (saved in the metadata; ~0 when the trigger is mid-screen).
    Only bins that hold a real tone have a meaningful phase.
  * Saves data/<MMDDYYYY>/scope/<name>_<HHMMSS>.npz/.csv/_meta.json/.png (run from the project root).
  * Changes only the waveform transfer format. --digitize (default) takes one new acquisition with
    :DIGitize and puts the scope back in RUN afterwards if it was running.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse, json, os, socket, struct, time
from datetime import datetime

import numpy as np

SCOPE_IP, SRC_IP = "169.254.254.254", "169.254.105.229"


# ----------------------------------------------------------------------------------------- VXI-11 ---
class VXI11Error(RuntimeError):
    pass


def _xdr_opaque(b):
    return struct.pack(">I", len(b)) + b + b"\0" * (-len(b) % 4)


class _RPC:
    """ONC-RPC over TCP with record marking (RFC 5531), AUTH_NULL."""

    def __init__(self, ip, port, src, timeout):
        self.s = socket.create_connection((ip, port), timeout=timeout,
                                          source_address=(src, 0) if src else None)
        self.xid = int(time.time()) & 0xFFFF

    def _recv_n(self, n):
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c:
                raise VXI11Error("connection closed")
            b += c
        return b

    def call(self, prog, vers, proc, args):
        self.xid += 1
        msg = struct.pack(">IIIIIIIIII", self.xid, 0, 2, prog, vers, proc, 0, 0, 0, 0) + args
        self.s.sendall(struct.pack(">I", 0x80000000 | len(msg)) + msg)
        rep = b""
        while True:
            hdr, = struct.unpack(">I", self._recv_n(4))
            rep += self._recv_n(hdr & 0x7FFFFFFF)
            if hdr & 0x80000000:
                break
        xid, mtype, rstat = struct.unpack(">III", rep[:12])
        if xid != self.xid or mtype != 1 or rstat != 0:
            raise VXI11Error(f"RPC reply rejected (xid {xid}/{self.xid}, type {mtype}, stat {rstat})")
        vlen, = struct.unpack(">I", rep[16:20])
        off = 20 + vlen + (-vlen % 4)
        astat, = struct.unpack(">I", rep[off:off + 4])
        if astat != 0:
            raise VXI11Error(f"RPC accept_stat {astat}")
        return rep[off + 4:]

    def close(self):
        self.s.close()


class VXI11:
    CORE, CORE_V = 0x0607AF, 1
    END, REASON_END = 0x08, 0x04

    def __init__(self, ip, src=SRC_IP, device="inst0", timeout=10.0):
        pm = _RPC(ip, 111, src, timeout)   # portmapper GETPORT(core, v1, TCP)
        port, = struct.unpack(">I", pm.call(100000, 2, 3, struct.pack(">IIII", self.CORE, self.CORE_V, 6, 0)))
        pm.close()
        if not port:
            raise VXI11Error("no VXI-11 core channel registered")
        self.rpc = _RPC(ip, port, src, timeout)
        self.io_ms = int(timeout * 1000)
        r = self.rpc.call(self.CORE, self.CORE_V, 10,  # create_link
                          struct.pack(">iII", 0x5C0E, 0, self.io_ms) + _xdr_opaque(device.encode()))
        err, self.lid, _abort, self.maxrecv = struct.unpack(">iiII", r[:16])
        if err:
            raise VXI11Error(f"create_link error {err}")

    def write(self, data):
        if isinstance(data, str):
            data = data.encode()
        chunk = max(self.maxrecv, 256)
        for i in range(0, max(len(data), 1), chunk):
            part = data[i:i + chunk]
            flags = self.END if i + chunk >= len(data) else 0
            r = self.rpc.call(self.CORE, self.CORE_V, 11,
                              struct.pack(">iIII", self.lid, self.io_ms, self.io_ms, flags) + _xdr_opaque(part))
            err, = struct.unpack(">i", r[:4])
            if err:
                raise VXI11Error(f"device_write error {err}")

    def read(self):
        out = b""
        while True:
            r = self.rpc.call(self.CORE, self.CORE_V, 12,
                              struct.pack(">iIIIII", self.lid, 1 << 20, self.io_ms, self.io_ms, 0, 0))
            err, reason, n = struct.unpack(">iII", r[:12])
            if err:
                raise VXI11Error(f"device_read error {err}" + (" (timeout)" if err == 15 else ""))
            out += r[12:12 + n]
            if reason & self.REASON_END:
                return out

    def close(self):
        try:
            self.rpc.call(self.CORE, self.CORE_V, 23, struct.pack(">i", self.lid))  # destroy_link
        finally:
            self.rpc.close()


# ------------------------------------------------------------------------------------------ scope ---
class Scope:
    def __init__(self, ip=SCOPE_IP, src=SRC_IP, timeout=20.0):
        self.io = VXI11(ip, src, timeout=timeout)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def write(self, c):
        self.io.write(c + "\n")

    def query(self, c):
        self.write(c)
        return self.io.read().decode("latin1").strip()

    def query_block(self, c):
        """IEEE 488.2 definite-length binary block (#<n><len><data>)."""
        self.write(c)
        b = self.io.read()
        if b[:1] != b"#":
            raise VXI11Error(f"expected a binary block, got {b[:40]!r}")
        nd = int(b[1:2])
        ln = int(b[2:2 + nd])
        return b[2 + nd:2 + nd + ln]

    def errors(self):
        out = []
        for _ in range(20):
            e = self.query(":SYST:ERR?")
            if e.startswith("+0") or e.startswith("0,"):
                break
            out.append(e)
        return out

    def displayed_channels(self):
        return [c for c in (1, 2, 3, 4) if self.query(f":CHAN{c}:DISP?").strip() in ("1", "ON")]

    def running(self):
        return bool(int(self.query(":OPER:COND?")) & 0x08)   # bit 3 = Run

    def digitize(self, chans):
        """One new acquisition on these channels (blocks until done; leaves the scope stopped)."""
        self.write(":DIG " + ",".join(f"CHAN{c}" for c in chans))
        self.query("*OPC?")

    def waveform(self, ch, points="MAX"):
        """Returns t (s, relative to the trigger), v (V), preamble dict."""
        self.write(f":WAV:SOUR CHAN{ch}")
        self.write(":WAV:FORM WORD")
        self.write(":WAV:BYT LSBF")
        self.write(":WAV:UNS 1")
        self.write(":WAV:POIN:MODE RAW")
        self.write(f":WAV:POIN {points}")
        keys = ["format", "type", "points", "count", "xinc", "xorig", "xref", "yinc", "yorig", "yref"]
        pre = dict(zip(keys, (float(x) for x in self.query(":WAV:PRE?").split(","))))
        raw = np.frombuffer(self.query_block(":WAV:DATA?"), dtype="<u2").astype(float)
        v = (raw - pre["yref"]) * pre["yinc"] + pre["yorig"]
        t = (np.arange(len(v)) - pre["xref"]) * pre["xinc"] + pre["xorig"]
        return t, v, pre

    def close(self):
        self.io.close()


# -------------------------------------------------------------------------------------------- FFT ---
def _window(name, n):
    if name == "rect":
        return np.ones(n)
    if name == "hann":
        return np.hanning(n)
    if name == "flattop":   # HFT / SRS flattop, < 0.01 dB scalloping
        a = [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]
        x = 2 * np.pi * np.arange(n) / (n - 1)
        return sum((-1) ** k * a[k] * np.cos(k * x) for k in range(5))
    raise ValueError(name)


def amp_phase_fft(t, v, window="flattop"):
    """Single-sided FFT: f (Hz), peak amplitude (V), phase (deg, cosine phase referred to t = 0)."""
    n = len(v)
    dt = (t[-1] - t[0]) / (n - 1)
    w = _window(window, n)
    X = np.fft.rfft(v * w)
    f = np.fft.rfftfreq(n, dt)
    amp = np.abs(X) / w.sum()
    amp[1:] *= 2
    if n % 2 == 0:
        amp[-1] /= 2
    phase = np.degrees(np.angle(X * np.exp(-2j * np.pi * f * t[0])))
    return f, amp, phase


def tones(f, amp, phase, n=10, min_rel_db=-60, guard=4):
    """Strongest local maxima (bin values), skipping DC; returns list of dicts."""
    a = amp.copy(); a[:guard] = 0
    thr = a.max() * 10 ** (min_rel_db / 20)
    out = []
    for _ in range(n):
        k = int(a.argmax())
        if a[k] < thr or a[k] == 0:
            break
        out.append(dict(f_Hz=float(f[k]), amp_V=float(amp[k]), phase_deg=float(phase[k])))
        a[max(k - guard, 0):k + guard + 1] = 0
    return sorted(out, key=lambda d: d["f_Hz"])


# ------------------------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", type=int, nargs="+", help="channels (default: those displayed)")
    ap.add_argument("--window", default="flattop", choices=["flattop", "hann", "rect"])
    ap.add_argument("--points", default="MAX")
    ap.add_argument("--no-digitize", action="store_true", help="read the last acquisition as is")
    ap.add_argument("--fmax", type=float, help="plot limit (Hz); default: whole span")
    ap.add_argument("--name", default="scope_fft")
    ap.add_argument("--ip", default=SCOPE_IP)
    ap.add_argument("--src", default=SRC_IP)
    a = ap.parse_args()

    with Scope(a.ip, a.src or None) as s:
        idn = s.query("*IDN?")
        s.write("*CLS")
        chans = a.ch or s.displayed_channels()
        if not chans:
            raise SystemExit("no channel displayed; pass --ch")
        was_running = s.running()
        if not a.no_digitize:
            s.digitize(chans)
        waves = {c: s.waveform(c, a.points) for c in chans}
        settings = dict(timebase_s_div=s.query(":TIM:SCAL?"), timebase_pos_s=s.query(":TIM:POS?"),
                        srate=s.query(":ACQ:SRAT?"), acq_type=s.query(":ACQ:TYPE?"),
                        **{f"ch{c}_{k}": s.query(f":CHAN{c}:{q}?") for c in chans
                           for k, q in [("V_div", "SCAL"), ("offset_V", "OFFS"), ("coupling", "COUP"),
                                        ("impedance", "IMP"), ("probe", "PROB")]})
        if was_running and not a.no_digitize:
            s.write(":RUN")
        errs = s.errors()
    print(idn)

    res, meta_ch = {}, {}
    for c, (t, v, pre) in waves.items():
        f, amp, ph = amp_phase_fft(t, v, a.window)
        res[c] = (t, v, f, amp, ph)
        tn = tones(f, amp, ph)
        t_center = float((t[0] + t[-1]) / 2)
        meta_ch[c] = dict(points=len(v), dt_s=float(t[1] - t[0]), t_first_s=float(t[0]), t_center_s=t_center,
                          df_Hz=float(f[1]), vpp_V=float(v.max() - v.min()), vrms_V=float(v.std()),
                          mean_V=float(v.mean()), tones=tn, preamble=pre)
        print(f"CH{c}: {len(v)} pts, fs {1/(t[1]-t[0])/1e6:g} MS/s, df {f[1]:.4g} Hz, "
              f"Vpp {v.max()-v.min():.4g} V, t_center {t_center*1e6:+.3f} us")
        for d in tn:
            print(f"    {d['f_Hz']/1e6:12.6f} MHz  {d['amp_V']*1e3:10.4f} mV  {d['phase_deg']:+8.2f} deg")
    if len(chans) > 1:   # relative phase at the strongest tone of the first channel
        k = int(np.argmax(res[chans[0]][3][4:])) + 4
        for c in chans[1:]:
            dph = (res[c][4][k] - res[chans[0]][4][k] + 180) % 360 - 180
            print(f"  CH{c} - CH{chans[0]} at {res[chans[0]][2][k]/1e6:.6f} MHz: {dph:+.2f} deg")

    now = datetime.now()
    outdir = os.path.join("data", now.strftime("%m%d%Y"), "scope")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{a.name}_{now.strftime('%H%M%S')}")
    np.savez(base + ".npz", **{f"{k}_ch{c}": arr for c, r in res.items()
                               for k, arr in zip(("t", "v", "f", "amp_V", "phase_deg"), r)})
    f0 = res[chans[0]][2]
    cols = [f0] + [x for c in chans for x in (res[c][3], res[c][4])]
    hdr = "freq_Hz," + ",".join(f"amp_ch{c}_V,phase_ch{c}_deg" for c in chans)
    np.savetxt(base + ".csv", np.column_stack(cols), delimiter=",", header=hdr, comments="", fmt="%.9g")
    json.dump(dict(idn=idn, time=now.isoformat(timespec="seconds"), args=vars(a), settings=settings,
                   channels=meta_ch, errors=errs), open(base + "_meta.json", "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(12, 10))
    for c in chans:
        t, v, f, amp, ph = res[c]
        ax[0].plot(t * 1e6, v, lw=.6, label=f"CH{c}")
        ax[1].semilogy(f / 1e6, np.maximum(amp, 1e-9), lw=.6, label=f"CH{c}")
        sig = amp > amp[4:].max() * 1e-3          # phase only where there is signal (> -60 dB)
        ax[2].plot(f[sig] / 1e6, ph[sig], ".", ms=3, label=f"CH{c}")
        for d in meta_ch[c]["tones"][:6]:
            ax[1].annotate(f"{d['f_Hz']/1e6:.4g} MHz\n{d['amp_V']*1e3:.3g} mV", (d["f_Hz"] / 1e6, d["amp_V"]),
                           textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
            ax[2].annotate(f"{d['phase_deg']:+.1f}", (d["f_Hz"] / 1e6, d["phase_deg"]),
                           textcoords="offset points", xytext=(4, 0), fontsize=7)
    fmax = (a.fmax or f0[-1]) / 1e6
    ax[0].set(xlabel="t (us, 0 = trigger)", ylabel="V", title=f"{a.name}: {idn.split(',')[1].strip()} capture")
    ax[1].set(xlabel="MHz", ylabel="peak amplitude (V)", xlim=(0, fmax),
              title=f"FFT, {a.window} window, df = {f0[1]:.4g} Hz")
    ax[2].set(xlabel="MHz", ylabel="phase (deg, re trigger)", xlim=(0, fmax), ylim=(-180, 180),
              title="phase (bins within 60 dB of the strongest tone)")
    for x in ax:
        x.grid(alpha=.3); x.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(base + ".png", dpi=120)
    print(f"errors: {errs or 'none'}; saved {base}.npz/.csv/_meta.json/.png")


if __name__ == "__main__":
    main()
