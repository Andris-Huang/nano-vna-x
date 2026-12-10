"""bench_v2 (12/08/2026): SRD-comb harmonic receiver, two mixers read on the scope.

    E4438C (.10, "RF", f_RF, P_RF) -> ZFRSC-42-S+ 2-way splitter
        a: -> LNA ZX60-123LN-S+ -> BPF+SRD board -> Mixer A (ZX05-43-S+) RF
        b: -> 2nd ZFRSC-42-S+ -> DUT port 1, and -> ZX47-40-S+ power detector -> scope CH3 (added 12/08 evening;
           it reads the DUT incident power a1).  DUT port 2 -> Mixer B (ZX05-43-S+) RF
    N5181A (.12, "LO", f_LO = f_RF - offset, P_LO) -> LNA ZX60-123LN-S+ -> BPF+SRD board
        -> ZC4PD-153-S+ 4-way splitter: port 1 -> Mixer A LO, ports 2/3 -> 50 ohm, port 4 -> Mixer B LO
    Mixer A IF -> scope CH1 ("phase reference"),  Mixer B IF -> scope CH2 ("DUT"),  detector -> CH3

Harmonic n lands at IF_n = n * (f_RF - f_LO) = n * offset (20 MHz default; was 50 MHz until 12/08). The phasor ratio
CH2_n / CH1_n removes the LO-comb phase and the source phase, so it is the DUT's n-th harmonic
response up to a fixed path term that a thru (DUT replaced by a thru) calibrates out.
f_RF is above f_LO, so the IF phase is phi_RF - phi_LO (no conjugation, unlike the lock-in setup).
Diagram: figure/bench_v2.png (src/plotting/make_bench_v2_diagram.py).

Library:
    from bench_v2 import BenchV2
    with BenchV2(p_rf=0, p_lo=0, offset=20e6) as b:   # sets powers, turns both outputs on
        b.tune(2.45e9)                                # RF at 2.45 GHz, LO at 2.43 GHz
        r = b.measure(nharm=3)                        # r["ch1"], r["ch2"]: complex peak-V phasors, n = 1..3
    # on exit both generators go back to the state they were found in

Sockets are bound to the instrument-LAN adapter (Tailscale takes the 169.254 route; see ff_s2p.py).
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import socket, time

import numpy as np

from scope import Scope, SCOPE_IP

SRC_IP = "169.254.105.229"
# 12/09 rewiring (bench_v3 hardware): N5181A .12 is now RF (-> splitter -> LNA -> on-board RF comb, and -> splitter
# -> detector / DUT); E4438C .10 is now LO (+10 dBm default -> 4-way splitter -> two on-board LO combs -> on-board mixers).
# Until 12/08 it was the other way round (E4438C RF, N5181A LO, both capped at +3 dBm after the 12/07 SRD instability).
RF_IP, LO_IP = "169.254.1.12", "169.254.1.10"   # N5181A (RF), E4438C (LO); .11 did not answer 12/08
# Power limits set by the user on 12/09: RF 0..+6 dBm, LO cap +16 dBm; LO default lowered to +10 dBm on 12/10.
MAX_DBM = {"rf": 6.0, "lo": 16.0}
MIN_DBM = {"rf": 0.0, "lo": -20.0}
DEFAULT_P_RF, DEFAULT_P_LO = 0.0, 10.0   # LO default +10 dBm since 12/10 (cap stays +16)
# Frequency ranges: N5181A (RF) reads 100 kHz-3 GHz (*OPT? 503, queried 12/09); E4438C (LO) s/n MY45091080 is
# 100 kHz-6 GHz (siggen.py). Heterodyne detection puts the LO at n*f_RF - offset, so n = 2 needs ~4.98 GHz.
RF_FREQ_HZ, LO_FREQ_HZ = (100e3, 3e9), (100e3, 6e9)
DEFAULT_OFFSET_HZ = 20e6


class Gen:
    """Agilent ESG/MXG over a raw SCPI socket (port 5025) bound to the instrument LAN."""

    def __init__(self, name, ip, src=SRC_IP, timeout=5.0):
        self.name, self.ip = name, ip
        self.s = socket.create_connection((ip, 5025), timeout=timeout, source_address=(src, 0) if src else None)
        self.f = self.s.makefile("rb")
        self.idn = self.query("*IDN?")
        self.write("*CLS")

    def write(self, c):
        self.s.sendall((c + "\n").encode())

    def query(self, c):
        self.write(c)
        return self.f.readline().decode().strip()

    def errors(self):
        out = []
        for _ in range(20):
            e = self.query(":SYST:ERR?")
            if e.startswith(("+0", "0")):
                break
            out.append(e)
        return out

    def set_power(self, dbm):
        if dbm > MAX_DBM[self.name] + 1e-9 or dbm < MIN_DBM[self.name] - 1e-9:
            raise ValueError(f"{self.name}: refusing {dbm} dBm (allowed {MIN_DBM[self.name]:+g}.."
                             f"{MAX_DBM[self.name]:+g} dBm)")
        self.write(f":POW {dbm:.3f} dBm")
        self.query("*OPC?")

    def set_freq(self, hz):
        self.write(f":FREQ {hz:.3f} Hz")
        self.query("*OPC?")

    def output(self, on):
        self.write(f":OUTP {1 if on else 0}")
        self.query("*OPC?")

    def state(self):
        return dict(freq=float(self.query(":FREQ?")), pow=float(self.query(":POW?")),
                    outp=self.query(":OUTP?") in ("1", "ON"))

    def restore(self, st):
        """Power first (capped), then frequency, then output state."""
        self.set_power(min(max(st["pow"], MIN_DBM[self.name]), MAX_DBM[self.name]))
        self.set_freq(st["freq"])
        self.output(st["outp"])

    def close(self):
        self.f.close(); self.s.close()


# ------------------------------------------------------------------------------- harmonic fit ---
def estimate_if(t, v, f_nom, frac=0.02):
    """Refine the IF fundamental near f_nom (within +-frac) from a zero-padded Hann FFT + parabolic peak."""
    n = len(v)
    nfft = 1 << int(np.ceil(np.log2(8 * n)))
    dt = (t[-1] - t[0]) / (n - 1)
    X = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(n), nfft))
    f = np.fft.rfftfreq(nfft, dt)
    m = (f > f_nom * (1 - frac)) & (f < f_nom * (1 + frac))
    if not m.any():
        return f_nom
    k = np.flatnonzero(m)[np.argmax(X[m])]
    if 0 < k < len(X) - 1:
        a, b, c = np.log(X[k - 1:k + 2] + 1e-30)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k * (f[1] - f[0]))


def harmonic_phasors(t, v, f_if, nharm):
    """Least-squares fit v = a0 + sum_n Re{c_n exp(j 2 pi n f_if t)} (t relative to the trigger).

    Returns c (complex, length nharm): |c_n| = peak volts, angle = cosine phase of harmonic n at t = 0.
    Works for any record length (no integer-period requirement); harmonics above Nyquist return nan.
    """
    fs = (len(t) - 1) / (t[-1] - t[0])
    cols = [np.ones_like(t)]
    for n in range(1, nharm + 1):
        w = 2 * np.pi * n * f_if * t
        cols += [np.cos(w), np.sin(w)]
    coef, *_ = np.linalg.lstsq(np.column_stack(cols), v, rcond=None)
    c = coef[1::2] - 1j * coef[2::2]
    c[np.arange(1, nharm + 1) * f_if >= fs / 2] = np.nan
    return c


# --------------------------------------------------------------------------- power detector ---
# ZX47-40-S+ (log detector, output falls ~25 mV/dB). The Mini-Circuits datasheet PDF refused automated
# fetches on 12/08, so this uses Mini-Circuits' own linear fits from AN47-001 / their blog
# "A 10 MHz to 6 GHz Power Meter" (2015): dBm = A(f) - 40 * V, with A = 42 (10 MHz), 41.7 (1 GHz),
# 39.25 (2 GHz), 44.7 (6 GHz); stated good to roughly -35..+15 dBm. A is interpolated linearly in f
# (2.4-2.5 GHz -> A ~ 39.8-40.0). Curve-derived, so expect ~+-1 dB absolute; replace DET_CAL with a
# bench calibration (e.g. against the FieldFox SA) when one exists.
DET_CAL = {"f_Hz": [10e6, 1e9, 2e9, 6e9], "A_dBm": [42.0, 41.7, 39.25, 44.7], "slope_dB_per_V": 40.0}
DET_RANGE_V = (0.5, 2.1)   # catalogue output range (+20 .. -40 dBm)


def detector_dbm(v, f_hz, cal=DET_CAL):
    """ZX47-40-S+ output voltage (V, high-Z load) -> input power (dBm) at RF frequency f_hz."""
    a = np.interp(f_hz, cal["f_Hz"], cal["A_dBm"])
    return a - cal["slope_dB_per_V"] * np.asarray(v, float)


def phasor_dbm(c, r_ohm=50.0):
    """Peak-V phasor at a 50-ohm scope input -> power in dBm."""
    return 10 * np.log10(np.abs(c) ** 2 / 2 / r_ohm) + 30


VDIV_STEPS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


# ------------------------------------------------------------------------------------- bench ---
class BenchV2:
    def __init__(self, p_rf=DEFAULT_P_RF, p_lo=DEFAULT_P_LO, offset=DEFAULT_OFFSET_HZ, src=SRC_IP, scope_ip=SCOPE_IP,
                 settle_s=0.05, outputs_on=True, det_ch=3):
        self.offset, self.settle_s, self.det_ch = float(offset), settle_s, det_ch
        self.rf = Gen("rf", RF_IP, src)
        self.lo = Gen("lo", LO_IP, src)
        self.prev = {"rf": self.rf.state(), "lo": self.lo.state()}
        try:
            self.scope = Scope(scope_ip, src)
        except Exception:
            self.rf.close(); self.lo.close()
            raise
        self.scope_was_running = self.scope.running()
        self.vdiv = {c: float(self.scope.query(f":CHAN{c}:SCAL?")) for c in (1, 2)}
        self.set_powers(p_rf, p_lo)
        if outputs_on:
            self.rf.output(True); self.lo.output(True)
        self.f_rf = self.prev["rf"]["freq"]

    def set_powers(self, p_rf, p_lo=None):
        self.rf.set_power(p_rf)
        self.p_rf = p_rf
        if p_lo is not None:
            self.lo.set_power(p_lo)
            self.p_lo = p_lo

    def tune(self, f_rf):
        """RF at f_rf, LO at f_rf - offset; waits settle_s after both report *OPC."""
        self.rf.set_freq(f_rf)
        self.lo.set_freq(f_rf - self.offset)
        time.sleep(self.settle_s)
        self.f_rf = f_rf

    def scope_settings(self):
        q = self.scope.query
        chans = (1, 2) + ((self.det_ch,) if self.det_ch else ())
        return dict(idn=q("*IDN?"), timebase_s_div=q(":TIM:SCAL?"), timebase_pos_s=q(":TIM:POS?"),
                    srate=q(":ACQ:SRAT?"), acq_type=q(":ACQ:TYPE?"), trig_source=q(":TRIG:SOUR?"),
                    **{f"ch{c}_{k}": q(f":CHAN{c}:{s}?") for c in chans
                       for k, s in [("V_div", "SCAL"), ("offset_V", "OFFS"), ("coupling", "COUP"),
                                    ("impedance", "IMP"), ("bwlimit", "BWL")]})

    def setup_scope(self, tdiv=1e-6, vdiv=0.05):
        """Preset: CH1/CH2 50 ohm DC, no BW limit, offset 0. Detector channel 1 Mohm DC, BW limit on,
        0.25 V/div centred at 1.3 V (covers 0.3-2.3 V). 1 us/div = 2 GSa/s, 20 k points, 200 periods
        of a 20 MHz IF. Edge trigger on CH1, auto sweep (the phase is taken CH2 vs CH1, so the
        trigger point does not matter)."""
        for c in (1, 2):
            for cmd in (f":CHAN{c}:DISP ON", f":CHAN{c}:IMP FIFT", f":CHAN{c}:COUP DC", f":CHAN{c}:BWL OFF",
                        f":CHAN{c}:OFFS 0", f":CHAN{c}:SCAL {vdiv}"):
                self.scope.write(cmd)
        if self.det_ch:
            c = self.det_ch
            for cmd in (f":CHAN{c}:DISP ON", f":CHAN{c}:IMP ONEM", f":CHAN{c}:COUP DC", f":CHAN{c}:BWL ON",
                        f":CHAN{c}:SCAL 0.25", f":CHAN{c}:OFFS 1.3"):
                self.scope.write(cmd)
        for cmd in (f":TIM:SCAL {tdiv}", ":TIM:POS 0", ":TRIG:MODE EDGE", ":TRIG:SOUR CHAN1",
                    ":TRIG:LEV 0", ":TRIG:SWE AUTO", ":ACQ:TYPE NORM"):
            self.scope.write(cmd)
        self.scope.query("*OPC?")
        self.vdiv = {c: float(self.scope.query(f":CHAN{c}:SCAL?")) for c in (1, 2)}

    def set_if_inputs(self):
        """CH1 (reference) and CH2 (DUT): 50 ohm, 0 V offset; verified by read-back. Called at the start of
        every sweep (user request 12/10, after CH1 was found at 1 Mohm / -48.5 mV)."""
        for c in (1, 2):
            self.scope.write(f":CHAN{c}:IMP FIFT")
            self.scope.write(f":CHAN{c}:OFFS 0")
        self.scope.query("*OPC?")
        for c in (1, 2):
            imp = self.scope.query(f":CHAN{c}:IMP?").strip().upper()
            off = float(self.scope.query(f":CHAN{c}:OFFS?"))
            if not imp.startswith("FIFT") or abs(off) > 1e-4:
                raise RuntimeError(f"scope CH{c} did not take 50 ohm / 0 V offset (reads {imp}, {off:+.4g} V)")

    def set_vdiv(self, ch, vdiv):
        self.scope.write(f":CHAN{ch}:SCAL {vdiv}")
        self.scope.query("*OPC?")
        self.vdiv[ch] = float(self.scope.query(f":CHAN{ch}:SCAL?"))

    def capture(self):
        """One simultaneous acquisition -> t, {ch: v}, {ch: preamble}."""
        chans = [1, 2] + ([self.det_ch] if self.det_ch else [])
        self.scope.digitize(chans)
        v, pre, t = {}, {}, None
        for c in chans:
            tc, v[c], pre[c] = self.scope.waveform(c)
            if t is None:
                t = tc
            elif len(tc) != len(t) or abs(tc[0] - t[0]) > 1e-15:
                raise RuntimeError("channel records have different time axes")
        return t, v, pre

    def measure(self, nharm=3, keep_wave=False):
        t, v, pre = self.capture()
        f_if = estimate_if(t, v[1], self.offset)
        c1 = harmonic_phasors(t, v[1], f_if, nharm)
        c2 = harmonic_phasors(t, v[2], f_if, nharm)
        out = dict(f_rf=self.f_rf, f_if=f_if, ch1=c1, ch2=c2, ratio=c2 / c1,
                   vpk1=float(np.abs(v[1]).max()), vpk2=float(np.abs(v[2]).max()),
                   npts=len(t), dt=float(pre[1]["xinc"]),
                   clip1=_overrange(v[1], self.vdiv[1]), clip2=_overrange(v[2], self.vdiv[2]))
        if self.det_ch:
            vd = float(v[self.det_ch].mean())
            out.update(vdet=vd, pdet_dbm=float(detector_dbm(vd, self.f_rf)),
                       vdet_std=float(v[self.det_ch].std()))
        if keep_wave:
            out.update(t=t, v1=v[1], v2=v[2], v3=v.get(self.det_ch))
        return out

    def autorange(self, freqs, fill=0.7):
        """Pick CH1/CH2 V/div (1-2-5) so the largest |v| over a pre-scan at freqs is <= fill * 4 div.
        Starts from a coarse range so nothing clips during the pre-scan."""
        for c in (1, 2):
            self.set_vdiv(c, 0.2)
        peak = {1: 0.0, 2: 0.0}
        for f in freqs:
            self.tune(f)
            r = self.measure(1)
            peak[1], peak[2] = max(peak[1], r["vpk1"]), max(peak[2], r["vpk2"])
        for c in (1, 2):
            self.set_vdiv(c, next((s for s in VDIV_STEPS if 4 * s * fill >= peak[c]), VDIV_STEPS[-1]))
        return dict(self.vdiv), peak

    def bump_range(self, ch):
        """One 1-2-5 step coarser on ch; False if already at the top."""
        i = VDIV_STEPS.index(min(VDIV_STEPS, key=lambda s: abs(np.log(s / self.vdiv[ch]))))
        if i + 1 < len(VDIV_STEPS):
            self.set_vdiv(ch, VDIV_STEPS[i + 1])
            return True
        return False

    def all_off(self):
        self.rf.output(False); self.lo.output(False)

    def close(self, restore=True):
        errs = {}
        try:
            for g in (self.rf, self.lo):
                try:
                    if restore:
                        g.restore(self.prev[g.name])
                    errs[g.name] = g.errors()
                finally:
                    g.close()
        finally:
            if self.scope_was_running:
                self.scope.write(":RUN")
            errs["scope"] = self.scope.errors()
            self.scope.close()
        self.close_errors = errs
        return errs

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _overrange(v, vdiv):
    """True if the trace leaves the screen (+-4 div, offset 0): treat as possibly clipped."""
    return bool(np.abs(v).max() >= 4 * vdiv * 0.98)
