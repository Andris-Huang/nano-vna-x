"""bench_v3: waveform storage, per-point spectra and a live (CW) mode on the 12/09 rewired bench.

Hardware since 12/09 (figure/bench_v3.png, src/plotting/make_bench_v3_diagram.py; see CHAIN below):
N5181A .12 = RF (0..+6 dBm) -> splitter -> LNA -> on-board RF comb -> on-board Mixer A, and -> splitter ->
detector (CH3) / DUT port 1; DUT port 2 -> on-board Mixer B. E4438C .10 = LO (+10 dBm) -> 4-way splitter ->
two on-board LO combs, one per mixer. Mixer A IF -> CH1 (phase reference), Mixer B IF -> CH2 (DUT).
Instrument driving is still bench_v2.BenchV2 (IPs, power caps and frequency ranges are set there).

Detection methods (ScanConfig3.method, LiveSession setting "method"):
  "harmonic"    harmonic mixing (as bench_v2): LO = f_RF - offset; harmonic n of the RF lands at n*offset
                because the LO comb supplies n*f_LO. One capture per point holds all harmonics.
  "heterodyne"  (12/09) one LO setting per harmonic: LO = n*f_RF - offset, so harmonic n lands at the IF
                offset itself. nharm captures per point (n = 1: fundamental, n = 2: 2nd harmonic; n = 3 would
                need LO > 6 GHz). Each harmonic has its own CH1/CH2 V/div (auto-ranged per row).

Storage:
  * Every point keeps its raw scope records (CH1/CH2/CH3 as 16-bit codes + preamble), one record per
    capture (1 for harmonic mixing, nharm for heterodyne). They are held in memory during a scan and, with
    ScanConfig3.save_waves == "all", written to <base>_wave.h5 after every row. With "key" only the key
    (X-parameter style) data below is saved.
  * Key data per point (P_RF, f_RF, harmonic n), saved in <base>.npz:
        ch1, ch2        complex peak-V phasors of harmonic n (at n*IF, or at IF for heterodyne), cosine phase
                        re the trigger
        pdet, vdet      DUT incident power a1 from the detector (dBm) and its raw voltage
        amp_db          P(CH2_n) [dBm, 50 ohm] - pdet
        phase_deg       angle(CH2_n) - angle(CH1_n)        DUT harmonic re the harmonic phase reference
        phase_xp_deg    angle(CH2_n) - n*angle(CH1_1)      DUT harmonic re the reference fundamental (P^n);
                                                           harmonic mixing only (NaN for heterodyne, where
                                                           each harmonic has its own LO phase)
        phase_ref_deg   angle(CH1_n) - n*angle(CH1_1)      shape of the reference comb (harmonic mixing only)
        snr1, snr2, f_if, over, vdiv (vdiv_n: per harmonic for heterodyne)
    Raw (not thru-calibrated), like bench_v2.
  * spectra(view(pt, n)): FFT of each channel in dBm (50 ohm) with absolute phase (re the trigger) and
    relative phase. The "raw" FFT is unwindowed, full span, all three channels, nothing masked.
  * FakeBench: simulated bench (same interface as BenchV2) for --demo; it models both methods.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import json, os, threading, time
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np

import bench_v2 as B
import bench_v2_scan as S
from scope import amp_phase_fft

ROOT = S.ROOT
CHAIN = ("12/09 rewiring. RF: N5181A .12 (0..+6 dBm) -> ZFRSC-42-S+ -> [a] LNA ZX60-123LN-S+ -> board RF comb "
         "(BPF+SRD) -> board Mixer A RF; [b] ZFRSC-42-S+ -> ZX47-40-S+ detector -> scope CH3, and -> DUT P1; "
         "DUT P2 -> board Mixer B RF. LO: E4438C .10 (+10 dBm) -> ZC4PD-153-S+ 4-way (P3/P4 50 ohm); "
         "P1 -> board LO comb 1 -> Mixer A LO, P2 -> board LO comb 2 -> Mixer B LO. "
         "Mixer A IF -> CH1 (phase reference), Mixer B IF -> CH2 (DUT). Scope DSO5014A.")
CHANS = (1, 2, 3)          # CH1 reference, CH2 DUT, CH3 detector
SCOPE_BW_HZ = 100e6
METHODS = {"harmonic": "harmonic mixing", "heterodyne": "heterodyne"}


def wrap(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def lo_freq(f_rf, offset, n, method):
    """LO frequency used to measure harmonic n."""
    return (n * f_rf - offset) if method == "heterodyne" else (f_rf - offset)


def n_captures(method, nharm):
    return nharm if method == "heterodyne" else 1


def check_settings(f_rf, offset, p_rf, p_lo, nharm, method="harmonic"):
    """Raise ValueError if a CW setting is outside the bench limits (used for every scan corner too)."""
    if method not in METHODS:
        raise ValueError(f"unknown detection method {method!r}")
    for name, p in (("rf", p_rf), ("lo", p_lo)):
        if p > B.MAX_DBM[name] + 1e-9 or p < B.MIN_DBM[name] - 1e-9:
            raise ValueError(f"P_{name.upper()} {p:+g} dBm outside {B.MIN_DBM[name]:+g}..{B.MAX_DBM[name]:+g} dBm")
    if offset <= 0 or nharm < 1:
        raise ValueError("IF offset and harmonics must be positive")
    lo_rng, rf_rng = B.LO_FREQ_HZ, B.RF_FREQ_HZ
    if not rf_rng[0] <= f_rf <= rf_rng[1]:
        raise ValueError(f"f_RF {f_rf/1e9:g} GHz outside the RF source range {rf_rng[1]/1e9:g} GHz max")
    for n in range(1, (nharm if method == "heterodyne" else 1) + 1):
        f_lo = lo_freq(f_rf, offset, n, method)
        if not lo_rng[0] <= f_lo <= lo_rng[1]:
            raise ValueError(f"LO for H{n} = {f_lo/1e9:.4f} GHz is outside the LO source range "
                             f"({lo_rng[0]/1e6:g} MHz-{lo_rng[1]/1e9:g} GHz)")
    top_if = offset if method == "heterodyne" else nharm * offset
    if top_if > SCOPE_BW_HZ:
        raise ValueError(f"IF {top_if/1e6:g} MHz is above the scope's 100 MHz bandwidth")


@dataclass
class ScanConfig3(S.ScanConfig):
    method: str = "harmonic"       # "harmonic" (harmonic mixing) or "heterodyne"
    save_waves: str = "all"        # "all": raw records of every point -> _wave.h5; "key": key data only
    auto_bump: bool = True         # re-measure one V/div range up when a trace goes off screen

    def check(self):
        F, P = self.freqs(), self.powers()
        for f in (F.min(), F.max()):
            for p in (P.min(), P.max()):
                check_settings(f, self.offset, p, self.p_lo, self.nharm, self.method)
        if self.nf < 1 or self.npow < 1 or self.navg < 1:
            raise ValueError("points and averages must be >= 1")

    @property
    def ncap(self):
        return n_captures(self.method, self.nharm)


# ------------------------------------------------------------------------------- measurement ---
def to_codes(v, pre):
    return np.rint((v - pre["yorig"]) / pre["yinc"] + pre["yref"]).clip(0, 65535).astype(np.uint16)


def set_lo(b, f_lo):
    """Retune only the LO (heterodyne harmonic step) and wait the settle time."""
    if getattr(b, "lo_f", None) is None or abs(b.lo_f - f_lo) > 0.5:
        b.lo.set_freq(f_lo)
        b.lo_f = f_lo
        time.sleep(b.settle_s)


def _tune(b, f_rf):
    b.tune(f_rf)
    b.lo_f = f_rf - b.offset


def _capture_fit(b, nh, f_nom):
    """One capture -> dict with phasors of nh harmonics of the IF found near f_nom."""
    t, v, pre = b.capture()
    f_if = B.estimate_if(t, v[1], f_nom)
    return dict(t=t, v=v, pre=pre, f_if=f_if,
                c1=B.harmonic_phasors(t, v[1], f_if, nh), c2=B.harmonic_phasors(t, v[2], f_if, nh),
                n1=S.noise_phasors(t, v[1], f_if, nh), n2=S.noise_phasors(t, v[2], f_if, nh),
                clip=[B._overrange(v[c], b.vdiv[c]) for c in (1, 2)])


def _measure_setting(b, nh, navg, auto_bump):
    """navg captures at the current setting, stepping V/div up on clipping. Returns (caps, over)."""
    for attempt in range(4):
        caps = [_capture_fit(b, nh, b.offset) for _ in range(navg)]
        over = [any(c["clip"][k] for c in caps) for k in (0, 1)]
        if not any(over) or not auto_bump:
            break
        if not all(b.bump_range(c) for c, o in zip((1, 2), over) if o):
            break
    return caps, over


def measure_point(b, nharm, navg=1, auto_bump=True, method="harmonic", vdiv_n=None, p_rf=None, p_lo=None):
    """Measure harmonics 1..nharm at the bench's current f_RF -> point dict (key data + raw records).
    harmonic mixing: one setting (LO = f_RF - offset), harmonics at n*IF.
    heterodyne:      LO = n*f_RF - offset for each n, harmonic n at the IF; vdiv_n[n] = {1: V/div, 2: V/div}
                     (updated in place when a trace clips) sets the scope range for each step."""
    f_rf = b.f_rf
    ch1, ch2, s1, s2, caps_out, over_all, f_ifs = [], [], [], [], [], [False, False], []
    steps = range(1, nharm + 1) if method == "heterodyne" else [0]
    for n in steps:
        if method == "heterodyne":
            set_lo(b, lo_freq(f_rf, b.offset, n, method))
            if vdiv_n and n in vdiv_n:
                for c in (1, 2):
                    if abs(b.vdiv[c] - vdiv_n[n][c]) > 1e-12:
                        b.set_vdiv(c, vdiv_n[n][c])
        nh = 1 if method == "heterodyne" else nharm
        caps, over = _measure_setting(b, nh, navg, auto_bump)
        if method == "heterodyne" and vdiv_n is not None:
            vdiv_n[n] = {1: b.vdiv[1], 2: b.vdiv[2]}
        c1 = np.mean([c["c1"] for c in caps], 0)
        c2 = np.mean([c["c2"] for c in caps], 0)
        ch1.extend(c1); ch2.extend(c2)
        s1.extend(20 * np.log10(np.abs(c1) / (np.mean([c["n1"] for c in caps], 0) / np.sqrt(navg))))
        s2.extend(20 * np.log10(np.abs(c2) / (np.mean([c["n2"] for c in caps], 0) / np.sqrt(navg))))
        over_all = [a or o for a, o in zip(over_all, over)]
        f_ifs.append(np.mean([c["f_if"] for c in caps]))
        last = caps[-1]
        vd = None
        if b.det_ch:
            vd = float(np.mean([c["v"][b.det_ch].mean() for c in caps]))
        caps_out.append(dict(t=last["t"], v=last["v"], pre=last["pre"], f_if=float(f_ifs[-1]),
                             f_lo=lo_freq(f_rf, b.offset, max(n, 1), method), over=over,
                             vdiv=(b.vdiv[1], b.vdiv[2]), vdet=vd))
    ch1, ch2 = np.array(ch1), np.array(ch2)
    pt = dict(method=method, f_rf=f_rf, offset=b.offset, p_rf=b.p_rf if p_rf is None else p_rf,
              p_lo=b.p_lo if p_lo is None else p_lo, nharm=nharm, navg=navg, f_if=float(np.mean(f_ifs)),
              ch1=ch1, ch2=ch2, snr1=np.array(s1), snr2=np.array(s2), over=over_all,
              vdiv=caps_out[0]["vdiv"], caps=caps_out, time=time.time())
    vds = [c["vdet"] for c in caps_out if c["vdet"] is not None]
    if vds:
        vd = float(np.mean(vds))
        pt.update(vdet=vd, pdet=float(B.detector_dbm(vd, f_rf)))
    else:
        pt.update(vdet=np.nan, pdet=np.nan)
    return key_data(pt)


def key_data(pt):
    """Add the derived X-parameter style quantities to a point dict (in place) and return it."""
    ch1, ch2 = np.asarray(pt["ch1"]), np.asarray(pt["ch2"])
    n = np.arange(1, len(ch1) + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pt["p1_dbm"] = B.phasor_dbm(ch1)
        pt["p2_dbm"] = B.phasor_dbm(ch2)
        pt["amp_db"] = pt["p2_dbm"] - pt["pdet"]
        pt["phase_deg"] = np.degrees(np.angle(ch2 / ch1))
        if pt.get("method", "harmonic") == "heterodyne":
            pt["phase_xp_deg"] = np.full(len(ch1), np.nan)
            pt["phase_ref_deg"] = np.full(len(ch1), np.nan)
        else:
            a1 = np.angle(ch1[0])
            pt["phase_xp_deg"] = wrap(np.degrees(np.angle(ch2) - n * a1))
            pt["phase_ref_deg"] = wrap(np.degrees(np.angle(ch1) - n * a1))
    return pt


def view(pt, n):
    """The point as seen for harmonic n: t/v/vdiv/over/f_lo of the capture that holds harmonic n
    (heterodyne: capture n; harmonic mixing: the single capture). Returns a shallow copy, or the point
    with t = None when no record is available."""
    if pt is None:
        return None
    q = dict(pt)
    caps = pt.get("caps") or []
    n = max(1, min(int(n), len(pt["ch1"])))
    q["cap_n"] = n
    k = (n - 1) if pt.get("method") == "heterodyne" else 0
    if k < len(caps) and caps[k] is not None and caps[k].get("t") is not None:
        c = caps[k]
        q.update(t=c["t"], v=c["v"], f_lo=c.get("f_lo"), cap_f_if=c.get("f_if", pt["f_if"]))
        if c.get("vdiv") is not None:
            q["vdiv"] = c["vdiv"]
        if c.get("over") is not None:
            q["over"] = list(c["over"])
    else:
        q.update(t=None, v=None, f_lo=lo_freq(pt["f_rf"], pt["offset"], n, pt.get("method", "harmonic")),
                 cap_f_if=pt["f_if"])
    return q


def spectra(q, window="flattop"):
    """Per-channel FFTs of a viewed point (view(pt, n)). Returns dict:
        f                          bin frequencies (Hz)
        dbm{c}, ph{c}              windowed FFT, dBm at 50 ohm and absolute phase (deg, re the trigger)
        rel2                       angle(CH2) - angle(CH1), bin by bin (deg)
        rel1                       harmonic mixing: angle(CH1) - (f / f_IF) * angle(CH1_1)  (= phase_ref_deg at n*IF)
                                   heterodyne:      angle(CH1) - (f / f_IF) * angle(CH1 tone of this capture)
        raw_dbm{c}, raw_ph{c}      rectangular window (no window), all bins, all channels
    CH3 is a 1 MOhm DC level: its dBm is the 50-ohm equivalent, not a real power."""
    t, v = q["t"], q["v"]
    out = {}
    for c in CHANS:
        if c not in v or v[c] is None:
            continue
        f, a, p = amp_phase_fft(t, v[c], window)
        out["f"] = f
        with np.errstate(divide="ignore"):
            out[f"dbm{c}"] = B.phasor_dbm(np.maximum(a, 1e-12))
        out[f"ph{c}"] = p
        _, a, p = amp_phase_fft(t, v[c], "rect")
        with np.errstate(divide="ignore"):
            out[f"raw_dbm{c}"] = B.phasor_dbm(np.maximum(a, 1e-12))
        out[f"raw_ph{c}"] = p
    het = q.get("method") == "heterodyne"
    a1 = np.degrees(np.angle(q["ch1"][q["cap_n"] - 1] if het else q["ch1"][0]))
    f_if = q.get("cap_f_if", q["f_if"])
    out["rel2"] = wrap(out["ph2"] - out["ph1"])
    out["rel1"] = wrap(out["ph1"] - out["f"] / f_if * a1)
    return out


# --------------------------------------------------------------------------------- waveforms ---
class WaveStore:
    """Raw scope records per (i_pow, j_freq, capture): uint16 codes (3, npts) + y preamble per channel
    + x preamble. Kept in memory; flush() appends finished points to an HDF5 file; get() reads lazily."""

    def __init__(self, shape, ncap=1, path=None):
        self.shape, self.ncap, self.path = shape, ncap, path
        self.mem, self.written = {}, set()

    def put(self, i, j, pt):
        recs = []
        for c in pt["caps"]:
            pre, v = c["pre"], c["v"]
            codes = np.zeros((3, len(c["t"])), np.uint16)
            y = np.zeros((3, 3))
            for k, ch in enumerate(CHANS):
                if ch in v:
                    codes[k] = to_codes(v[ch], pre[ch])
                    y[k] = pre[ch]["yinc"], pre[ch]["yorig"], pre[ch]["yref"]
            p1 = pre[1]
            recs.append((codes, y, np.array([p1["xinc"], p1["xorig"], p1["xref"]])))
        self.mem[(i, j)] = recs

    @staticmethod
    def _decode(codes, y, x):
        n = codes.shape[1]
        t = (np.arange(n) - x[2]) * x[0] + x[1]
        v = {c: (codes[k].astype(float) - y[k, 2]) * y[k, 0] + y[k, 1] for k, c in enumerate(CHANS)}
        return t, v

    def get(self, i, j):
        """List of (t, {ch: v}) per capture, or None."""
        if (i, j) in self.mem:
            return [self._decode(*r) for r in self.mem[(i, j)]]
        if self.path and os.path.exists(self.path):
            import h5py
            with h5py.File(self.path, "r") as h:
                if not h["filled"][i, j]:
                    return None
                codes, y, x = h["codes"][i, j], h["y"][i, j], h["x"][i, j]
            if codes.ndim == 2:                       # files written before 12/09 heterodyne support
                codes, y, x = codes[None], y[None], x[None]
            return [self._decode(codes[k], y[k], x[k]) for k in range(codes.shape[0])]
        return None

    def flush(self):
        """Write points not yet on disk to self.path."""
        import h5py
        todo = [k for k in self.mem if k not in self.written]
        if not todo or not self.path:
            return
        npts = self.mem[todo[0]][0][0].shape[1]
        nc = self.ncap
        with h5py.File(self.path, "a") as h:
            if "codes" not in h:
                h.create_dataset("codes", self.shape + (nc, 3, npts), np.uint16, chunks=(1, 1, nc, 3, npts))
                h.create_dataset("y", self.shape + (nc, 3, 3), float)
                h.create_dataset("x", self.shape + (nc, 3), float)
                h.create_dataset("filled", self.shape, bool)
                h.attrs["channels"] = list(CHANS)
                h.attrs["layout"] = "codes[i_pow, j_freq, capture, ch] uint16; v = (code - yref) * yinc + yorig; " \
                                    "y[..., ch] = (yinc, yorig, yref); x = (xinc, xorig, xref); " \
                                    "t = (k - xref) * xinc + xorig (s re the trigger); capture = harmonic n-1 " \
                                    "for heterodyne, 0 for harmonic mixing"
            for (i, j) in todo:
                recs = self.mem[(i, j)]
                if len(recs) != nc or any(r[0].shape[1] != h["codes"].shape[-1] for r in recs):
                    continue          # record length changed mid-scan: keep it in memory only
                h["codes"][i, j] = np.stack([r[0] for r in recs])
                h["y"][i, j] = np.stack([r[1] for r in recs])
                h["x"][i, j] = np.stack([r[2] for r in recs])
                h["filled"][i, j] = True
                self.written.add((i, j))


# ----------------------------------------------------------------------------------- results ---
class Result3(S.Result):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.waves = WaveStore((len(self.P), len(self.F)), cfg.ncap)
        self.vdiv_n = np.full((len(self.P), cfg.ncap, 2), np.nan)
        self.f_lo = np.full((len(self.P), len(self.F), cfg.ncap), np.nan)
        self.npts = 0

    def set_point(self, i, j, pt, t0):
        self.ch1[i, j], self.ch2[i, j] = pt["ch1"], pt["ch2"]
        self.snr1[i, j], self.snr2[i, j] = pt["snr1"], pt["snr2"]
        self.vdet[i, j], self.pdet[i, j] = pt["vdet"], pt["pdet"]
        self.f_if[i, j], self.over[i, j] = pt["f_if"], pt["over"]
        self.t_point[i, j] = time.time() - t0
        for k, c in enumerate(pt["caps"]):
            self.vdiv_n[i, k] = c["vdiv"]
            self.f_lo[i, j, k] = c["f_lo"]
        self.vdiv[i] = pt["caps"][0]["vdiv"]
        self.waves.put(i, j, pt)
        self.npts = len(pt["caps"][0]["t"])

    def _n_angles(self):
        n = np.arange(1, self.cfg.nharm + 1)
        return n, np.angle(self.ch1[..., :1])

    @property
    def phase_xp_deg(self):
        if self.cfg.method == "heterodyne":
            return np.full(self.ch1.shape, np.nan)
        n, a1 = self._n_angles()
        return wrap(np.degrees(np.angle(self.ch2) - n * a1))

    @property
    def phase_ref_deg(self):
        if self.cfg.method == "heterodyne":
            return np.full(self.ch1.shape, np.nan)
        n, a1 = self._n_angles()
        return wrap(np.degrees(np.angle(self.ch1) - n * a1))

    def arrays(self):
        d = super().arrays()
        d.update(phase_xp_deg=self.phase_xp_deg, phase_ref_deg=self.phase_ref_deg, vdiv_n=self.vdiv_n,
                 f_lo=self.f_lo)
        return d

    def measured(self, i, j):
        return bool(np.isfinite(self.pdet[i, j]) or np.isfinite(self.ch2[i, j, 0]))

    def point(self, i, j):
        """Point dict for display (same keys as measure_point); caps carry t/v when records exist."""
        m = self.cfg.method
        recs = self.waves.get(i, j)
        caps = []
        for k in range(self.cfg.ncap):
            vd = self.vdiv_n[i, k] if np.isfinite(self.vdiv_n[i, k]).all() else self.vdiv[i]
            c = dict(t=None, v=None, f_if=self.f_if[i, j], vdiv=tuple(vd), over=None,
                     f_lo=lo_freq(self.F[j], self.cfg.offset, k + 1, m))
            if recs is not None and k < len(recs):
                c["t"], c["v"] = recs[k]
            caps.append(c)
        pt = dict(method=m, f_rf=self.F[j], p_rf=self.P[i], p_lo=self.cfg.p_lo, offset=self.cfg.offset,
                  nharm=self.cfg.nharm, navg=self.cfg.navg, f_if=self.f_if[i, j], ch1=self.ch1[i, j],
                  ch2=self.ch2[i, j], snr1=self.snr1[i, j], snr2=self.snr2[i, j], vdet=self.vdet[i, j],
                  pdet=self.pdet[i, j], over=list(self.over[i, j]), vdiv=tuple(self.vdiv[i]), caps=caps)
        return key_data(pt)


def load(path):
    """Rebuild a Result3 from <base>.npz + _meta.json (+ _wave.h5 if present). Also opens bench_v2 scans."""
    base = path[:-4] if path.endswith(".npz") else path
    meta = json.load(open(base + "_meta.json"))
    cfg = ScanConfig3(**{k: v for k, v in meta["config"].items() if k in ScanConfig3.__dataclass_fields__})
    d = np.load(base + ".npz")
    res = Result3(cfg)
    for k in ("ch1", "ch2", "snr1", "snr2", "vdet", "pdet", "f_if", "over", "vdiv", "t_point", "vdiv_n", "f_lo"):
        if k in d:
            setattr(res, k, d[k])
    res.F, res.P = d["f_rf"], d["p_rf"]
    res.waves = WaveStore((len(res.P), len(res.F)), cfg.ncap, base + "_wave.h5")
    return res, meta


# ------------------------------------------------------------------------------- demo bench ---
class FakeGen:
    def __init__(self, name, freq):
        self.name, self.idn = name, f"DEMO {name}"
        self.freq, self.pow, self.outp = freq, 0.0, False

    def set_power(self, dbm):
        if dbm > B.MAX_DBM[self.name] + 1e-9 or dbm < B.MIN_DBM[self.name] - 1e-9:
            raise ValueError(f"{self.name}: refusing {dbm} dBm")
        self.pow = dbm

    def set_freq(self, hz):
        rng = B.RF_FREQ_HZ if self.name == "rf" else B.LO_FREQ_HZ
        if not rng[0] <= hz <= rng[1]:
            raise ValueError(f"{self.name}: {hz/1e9:g} GHz out of range")
        self.freq = hz

    def output(self, on):
        self.outp = bool(on)

    def state(self):
        return dict(freq=self.freq, pow=self.pow, outp=self.outp)

    def restore(self, st):
        self.pow = min(max(st["pow"], B.MIN_DBM[self.name]), B.MAX_DBM[self.name])
        self.freq, self.outp = st["freq"], st["outp"]

    def errors(self):
        return []

    def close(self):
        pass


class FakeBench(B.BenchV2):
    """Simulated bench: RF comb harmonics k*f_RF (CH1 path) and DUT harmonics (CH2 path) mixed with LO comb
    harmonics m*f_LO; every product |k*f_RF - m*f_LO| below 200 MHz appears on the scope. Covers harmonic
    mixing (k = m) and heterodyne (m = 1, LO near k*f_RF). Random trigger time every capture (absolute phases
    move, relative ones do not), 8-bit quantisation, clipping at +-4 div, detector on CH3."""
    NPTS, DT = 20000, 0.5e-9

    def __init__(self, p_rf=B.DEFAULT_P_RF, p_lo=B.DEFAULT_P_LO, offset=B.DEFAULT_OFFSET_HZ, settle_s=0.0,
                 outputs_on=True, det_ch=3, capture_s=0.15, **_):
        self.offset, self.settle_s, self.det_ch, self.capture_s = float(offset), settle_s, det_ch, capture_s
        self.rf, self.lo = FakeGen("rf", 2.45e9), FakeGen("lo", 2.43e9)
        self.prev = {"rf": self.rf.state(), "lo": self.lo.state()}
        self.scope, self.scope_was_running = None, False
        self.vdiv = {1: 0.05, 2: 0.05}
        self.rng = np.random.default_rng()
        self.set_powers(p_rf, p_lo)
        if outputs_on:
            self.rf.output(True); self.lo.output(True)
        self.f_rf = self.rf.freq

    def tune(self, f_rf):
        self.rf.set_freq(f_rf); self.lo.set_freq(f_rf - self.offset)
        self.f_rf = f_rf
        time.sleep(self.settle_s)

    def set_vdiv(self, ch, vdiv):
        self.vdiv[ch] = vdiv

    def setup_scope(self, *a, **k):
        self.vdiv = {1: 0.05, 2: 0.05}

    def set_if_inputs(self):
        pass

    def scope_settings(self):
        return dict(idn="DEMO scope", ch1_V_div=self.vdiv[1], ch2_V_div=self.vdiv[2])

    def capture(self):
        time.sleep(self.capture_s)
        n, dt, rng = self.NPTS, self.DT, self.rng
        t = (np.arange(n) - n // 2) * dt
        f_rf, f_lo = self.rf.freq, self.lo.freq
        tau = rng.uniform(0, 1 / self.offset)              # trigger lands anywhere in an IF period
        rf_on, lo_on = self.rf.outp, self.lo.outp
        pin = self.rf.pow - 7.0                           # DUT incident power (two 2-way splitters)
        lo_gain = 10 ** (np.clip(self.lo.pow - 16, -20, 3) / 20) if lo_on else 0.0
        v1, v2 = np.zeros(n), np.zeros(n)
        if rf_on and lo_on:
            for k in range(1, 6):                         # RF / DUT harmonic
                psi = 0.3 * k * k + 0.2 * k * (f_rf - 2.45e9) / 50e6
                a1 = 0.06 * 10 ** ((self.rf.pow - 3) / 20) / k
                dbm = -40 + k * (pin + 12) - 15 * (k - 1)
                a2 = np.sqrt(2 * 50 * 10 ** ((dbm - 30) / 10))
                th = -2 * np.pi * k * f_rf * 4e-9 + 0.02 * k * (pin + 12)
                for m in range(1, 6):                     # LO comb harmonic
                    f_if = k * f_rf - m * f_lo
                    if not 0 < f_if < 200e6:
                        continue
                    g = lo_gain / m * (1.0 if f_lo < 3.2e9 else 0.7)
                    ph_lo = 0.5 * m * m
                    w = 2 * np.pi * f_if * (t + tau)
                    v1 += g * a1 * np.cos(w + psi - ph_lo)
                    v2 += g * a2 * np.cos(w + psi + th - ph_lo)
        v1 += 0.0005 * np.sin(2 * np.pi * 3.3e6 * t)       # small spur
        v1 += rng.normal(0, 3e-4, n); v2 += rng.normal(0, 3e-4, n)
        a_det = np.interp(f_rf, B.DET_CAL["f_Hz"], B.DET_CAL["A_dBm"])
        vdet = (a_det - (pin if rf_on else -60)) / B.DET_CAL["slope_dB_per_V"]
        v3 = np.clip(vdet, 0.5, 2.1) + rng.normal(0, 4e-3, n)
        v, pre = {}, {}
        for c, x, vdiv, off in ((1, v1, self.vdiv[1], 0.0), (2, v2, self.vdiv[2], 0.0), (3, v3, 0.25, 1.3)):
            step = 8 * vdiv / 256
            x = np.clip(np.round((x - off) / step) * step, -4 * vdiv, 4 * vdiv - step) + off
            p = dict(format=1, type=0, points=n, count=1, xinc=dt, xorig=t[0], xref=0,
                     yinc=10 * vdiv / 65536, yorig=off, yref=32768)
            codes = to_codes(x, p)
            v[c] = (codes.astype(float) - p["yref"]) * p["yinc"] + p["yorig"]
            pre[c] = p
        return t, v, pre

    def close(self, restore=True):
        if restore:
            self.rf.restore(self.prev["rf"]); self.lo.restore(self.prev["lo"])
        self.close_errors = {}
        return {}


def open_bench(demo, **kw):
    return (FakeBench if demo else B.BenchV2)(**kw)


def autorange_n(b, freqs, n, method, fill=0.7):
    """CH1/CH2 V/div for harmonic step n (heterodyne: LO = n*f - offset; harmonic mixing: n ignored)
    from a pre-scan at freqs. Returns {1: V/div, 2: V/div}."""
    for c in (1, 2):
        b.set_vdiv(c, 0.2)
    peak = {1: 0.0, 2: 0.0}
    for f in freqs:
        _tune(b, f)
        set_lo(b, lo_freq(f, b.offset, n, method))
        t, v, _ = b.capture()
        peak = {c: max(peak[c], float(np.abs(v[c]).max())) for c in (1, 2)}
    for c in (1, 2):
        b.set_vdiv(c, next((s for s in B.VDIV_STEPS if 4 * s * fill >= peak[c]), B.VDIV_STEPS[-1]))
    return {1: b.vdiv[1], 2: b.vdiv[2]}


# -------------------------------------------------------------------------------------- scan ---
def run_scan(cfg: ScanConfig3, on_point=None, on_row=None, stop_event: threading.Event = None, log=print,
             outdir=None, demo=False, on_step=None):
    """2-D scan (power outer, frequency inner). Callbacks: on_point(res, i, j), on_row(res, i),
    on_step(text) for sub-point progress (auto-range, heterodyne harmonic steps).
    Saves <base>.npz/_meta.json/.png (+ _wave.h5 when cfg.save_waves == "all") after every row.
    Generators are restored on exit (including stop and error). Returns (res, base)."""
    cfg.check()
    if cfg.save_waves not in ("all", "key"):
        raise ValueError("save_waves must be 'all' or 'key'")
    now = datetime.now()
    outdir = outdir or os.path.join(ROOT, "data", now.strftime("%m%d%Y"), "bench_v3")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{cfg.name}_{now.strftime('%H%M%S')}")
    res = Result3(cfg)
    if cfg.save_waves == "all":
        res.waves.path = base + "_wave.h5"
    F, P, N, M = res.F, res.P, cfg.nharm, cfg.method
    step = on_step or (lambda s: None)
    meta = dict(time=now.isoformat(timespec="seconds"), bench="bench_v3" + (" DEMO" if demo else ""),
                chain=CHAIN, config=asdict(cfg), method=METHODS[M], det_cal=B.DET_CAL,
                power_caps_dBm=B.MAX_DBM, power_min_dBm=B.MIN_DBM, rf_ip=B.RF_IP, lo_ip=B.LO_IP,
                wave_file=res.waves.path,
                lo_plan=("LO = n*f_RF - offset for harmonic n (one capture each), harmonic at the IF"
                         if M == "heterodyne" else "LO = f_RF - offset, harmonic n at n*offset"),
                conventions="amp_db = P(CH2_n) [dBm, 50 ohm scope input] - pdet [dBm]; phase_deg = "
                            "angle(CH2_n) - angle(CH1_n); phase_xp_deg = angle(CH2_n) - n angle(CH1_1) and "
                            "phase_ref_deg = angle(CH1_n) - n angle(CH1_1) (harmonic mixing only); ch1/ch2 "
                            "complex peak-V phasors (cosine phase re the trigger); raw (no thru cal)",
                status="running")

    def save():
        np.savez(base + ".npz", **res.arrays())
        json.dump(meta, open(base + "_meta.json", "w"), indent=2, default=str)
        if cfg.save_waves == "all":
            res.waves.flush()

    t0 = time.time()
    b = open_bench(demo, p_rf=P[0], p_lo=cfg.p_lo, offset=cfg.offset, settle_s=cfg.settle_s)
    try:
        meta["gen_prev"] = b.prev
        meta["idn"] = dict(rf=b.rf.idn, lo=b.lo.idn)
        if cfg.setup_scope:
            b.setup_scope()
        b.set_if_inputs()                 # CH1/CH2 50 ohm, 0 V offset at the start of every sweep
        log("scope CH1/CH2 set to 50 ohm, 0 V offset")
        meta["scope"] = b.scope_settings()
        ar_f = np.linspace(cfg.fstart, cfg.fstop, max(2, cfg.autorange_freqs))
        for i, p in enumerate(P):
            if stop_event is not None and stop_event.is_set():
                meta["status"] = "stopped"
                break
            b.set_powers(p)
            vdiv_n = {}
            for n in range(1, cfg.ncap + 1):
                step(f"row {i+1}/{len(P)}: auto-ranging" + (f" H{n}" if M == "heterodyne" else ""))
                vdiv_n[n] = autorange_n(b, ar_f, n, M)
            log(f"P_RF {p:+.2f} dBm: V/div " + "; ".join(
                (f"H{n} " if M == "heterodyne" else "") + f"CH1 {vd[1]*1e3:g} mV, CH2 {vd[2]*1e3:g} mV"
                for n, vd in vdiv_n.items()))
            if M != "heterodyne":
                for c in (1, 2):
                    b.set_vdiv(c, vdiv_n[1][c])
            for j, f in enumerate(F):
                if stop_event is not None and stop_event.is_set():
                    break
                _tune(b, f)
                pt = measure_point(b, N, cfg.navg, cfg.auto_bump, M, vdiv_n if M == "heterodyne" else None)
                res.set_point(i, j, pt, t0)
                if on_point:
                    on_point(res, i, j)
            el = time.time() - t0
            meta["elapsed_s"] = round(el, 1)
            a = res.amp_db[i]
            log(f"row {i+1}/{len(P)} P_RF {p:+.2f} dBm done ({el:.0f} s): P_det {np.nanmedian(res.pdet[i]):+.1f} dBm; "
                + "; ".join(f"H{n+1} {np.nanmedian(a[:, n]):+.1f} dB, SNR {np.nanmedian(res.snr2[i, :, n]):.0f} dB"
                            for n in range(N)))
            save()
            if on_row:
                on_row(res, i)
        else:
            meta["status"] = "done"
    except BaseException as e:
        meta["status"] = f"error: {e!r}"
        raise
    finally:
        try:
            b.all_off()
        finally:
            meta["close_errors"] = b.close()
            meta["elapsed_s"] = round(time.time() - t0, 1)
            save()
            try:
                S.plot_maps(res, base + ".png")
            except Exception as e:
                log(f"plot failed: {e!r}")
    log(f"{meta['status']} in {meta['elapsed_s']:.0f} s; generators off and restored; saved {base}.npz"
        + (" + _wave.h5" if cfg.save_waves == "all" else " (key data only)"))
    return res, base


# -------------------------------------------------------------------------------------- live ---
LIVE_DEFAULTS = dict(method="harmonic", f_rf=2.45e9, offset=20e6, p_rf=B.DEFAULT_P_RF, p_lo=B.DEFAULT_P_LO,
                     nharm=3, navg=1, settle_s=0.05, interval_s=0.2, rf_on=True, lo_on=True, auto_bump=True)


class LiveSession:
    """CW monitor: one bench setting, captured over and over. update(**kw) changes settings between
    captures; request("autorange") re-ranges CH1/CH2 (per harmonic for heterodyne). Sources are switched
    off and restored when run() returns."""

    def __init__(self, settings=None, demo=False, setup_scope=True, log=print):
        self.s = dict(LIVE_DEFAULTS, **(settings or {}))
        self._check(self.s)
        self.demo, self.setup_scope, self.log = demo, setup_scope, log
        self.lock = threading.Lock()
        self.pending, self.requests = {}, set()
        self.vdiv_n = {}

    @staticmethod
    def _check(s):
        check_settings(s["f_rf"], s["offset"], s["p_rf"], s["p_lo"], s["nharm"], s["method"])

    def update(self, **kw):
        self._check(dict(self.s, **self.pending, **kw))
        with self.lock:
            self.pending.update(kw)

    def request(self, what):
        with self.lock:
            self.requests.add(what)

    def _apply(self, b, first=False):
        with self.lock:
            kw, self.pending = self.pending, {}
            req, self.requests = self.requests, set()
        changed = {k for k, v in kw.items() if first or self.s.get(k) != v}
        self.s.update(kw)
        s = self.s
        if first or changed & {"p_rf", "p_lo"}:
            b.set_powers(s["p_rf"], s["p_lo"])
        if first or "offset" in changed:
            b.offset = float(s["offset"])
        b.settle_s = s["settle_s"]
        if first or "rf_on" in changed:
            b.rf.output(s["rf_on"])
        if first or "lo_on" in changed:
            b.lo.output(s["lo_on"])
        if changed - {"interval_s", "navg", "auto_bump"}:
            self.log("live: " + ", ".join(f"{k}={s[k]:g}" if isinstance(s[k], float) else f"{k}={s[k]}"
                                          for k in sorted(changed)))
        if first or "autorange" in req or changed & {"p_rf", "p_lo", "f_rf", "offset", "rf_on", "lo_on",
                                                       "method", "nharm"}:
            self.vdiv_n = {n: autorange_n(b, [s["f_rf"]], n, s["method"])
                           for n in range(1, n_captures(s["method"], s["nharm"]) + 1)}
            self.log("live: V/div " + "; ".join(f"H{n} CH1 {v[1]*1e3:g} mV, CH2 {v[2]*1e3:g} mV"
                                                for n, v in self.vdiv_n.items()))
        _tune(b, s["f_rf"])
        if s["method"] != "heterodyne":
            for c in (1, 2):
                b.set_vdiv(c, self.vdiv_n[1][c])

    def run(self, on_point, stop_event):
        b = open_bench(self.demo, p_rf=self.s["p_rf"], p_lo=self.s["p_lo"], offset=self.s["offset"],
                       settle_s=self.s["settle_s"], outputs_on=False)
        try:
            if self.setup_scope:
                b.setup_scope()
            b.set_if_inputs()             # CH1/CH2 50 ohm, 0 V offset
            self._apply(b, first=True)
            while not stop_event.is_set():
                self._apply(b)
                s = self.s
                het = s["method"] == "heterodyne"
                pt = measure_point(b, int(s["nharm"]), int(s["navg"]), s["auto_bump"], s["method"],
                                   self.vdiv_n if het else None)
                pt.update(rf_on=s["rf_on"], lo_on=s["lo_on"])
                on_point(pt)
                stop_event.wait(s["interval_s"])
        finally:
            try:
                b.all_off()
            finally:
                b.close()
            self.log("live stopped; generators off and restored")


def save_snapshot(pt, name="live", outdir=None):
    """Save one point (raw records of every capture + key data + settings) to
    data/<date>/bench_v3/<name>_HHMMSS.npz/_meta.json. Records: t_k, v1_k, v2_k, v3_k for capture k."""
    now = datetime.now()
    outdir = outdir or os.path.join(ROOT, "data", now.strftime("%m%d%Y"), "bench_v3")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{name}_{now.strftime('%H%M%S')}")
    arr = {}
    for k, c in enumerate(pt["caps"]):
        arr[f"t_{k}"] = c["t"]
        arr.update({f"v{ch}_{k}": c["v"][ch] for ch in CHANS if ch in c["v"]})
    for k in ("ch1", "ch2", "snr1", "snr2", "p1_dbm", "p2_dbm", "amp_db", "phase_deg", "phase_xp_deg",
              "phase_ref_deg"):
        arr[k] = np.asarray(pt[k])
    np.savez(base + ".npz", **arr)
    meta = {k: pt[k] for k in ("method", "f_rf", "offset", "p_rf", "p_lo", "nharm", "navg", "f_if", "vdet",
                               "pdet", "over", "vdiv", "rf_on", "lo_on") if k in pt}
    meta["captures"] = [dict(f_lo=c.get("f_lo"), f_if=c.get("f_if"), vdiv=c.get("vdiv"), over=c.get("over"))
                        for c in pt["caps"]]
    meta.update(time=now.isoformat(timespec="seconds"), bench="bench_v3 live snapshot", det_cal=B.DET_CAL)
    json.dump(meta, open(base + "_meta.json", "w"), indent=2, default=lambda o: o.tolist()
              if hasattr(o, "tolist") else str(o))
    return base
