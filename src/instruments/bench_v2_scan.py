"""bench_v2 2-D scan engine: RF power (outer) x RF frequency (inner), harmonics n = 1..N.

Used by test_codes/bench_v2_sweep.py (CLI) and test_codes/bench_v2_gui.py (GUI).

Per point (P_RF, f_RF):
    ch1[n], ch2[n]   complex peak-V phasors of n*IF on CH1 ("phase reference") and CH2 ("DUT"), 50 ohm
    pdet             DUT incident power a1 from the ZX47-40-S+ on CH3 (dBm, bench_v2.detector_dbm)
    amp_db[n]        P(CH2_n) [dBm at the scope] - pdet  : DUT b2 harmonic n IF power re the incident power
                     (raw: still contains mixer conversion loss and cables)
    phase_deg[n]     angle(CH2_n) - angle(CH1_n)        : DUT harmonic phase re the phase reference (raw)
    snr1/snr2[n]     tone / off-bin noise (dB); phases with snr2 < ~10 dB are noise
Each power row starts with a CH1/CH2 auto-range pre-scan; a point that goes off-screen is re-measured
one range up. Results are saved (npz + _meta.json + png) after every row and at the end.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import json, os, threading, time
from dataclasses import dataclass, asdict, field
from datetime import datetime

import numpy as np

import bench_v2 as B

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAIN = ("E4438C .10 (RF) -> ZFRSC-42-S+ -> [a] LNA ZX60-123LN-S+ -> BPF+SRD -> Mixer A RF; "
         "[b] ZFRSC-42-S+ -> DUT P1 and ZX47-40-S+ detector -> scope CH3; DUT P2 -> Mixer B RF. "
         "N5181A .12 (LO = RF - offset) -> LNA ZX60-123LN-S+ -> BPF+SRD -> ZC4PD-153-S+ "
         "(P1 -> Mixer A LO, P2/P3 50 ohm, P4 -> Mixer B LO). Mixer A IF -> CH1 (phase reference), "
         "Mixer B IF -> CH2 (DUT). Mixers ZX05-43-S+. Scope DSO5014A.")
NOISE_OFFSETS_HZ = (0.7e6, -0.9e6, 1.3e6)   # off-bin probes for the noise estimate


@dataclass
class ScanConfig:
    fstart: float = 2.4e9
    fstop: float = 2.5e9
    nf: int = 101
    pstart: float = 0.0      # RF limits 0..+6 dBm since the 12/09 rewiring (bench_v2.MIN_DBM / MAX_DBM)
    pstop: float = 6.0
    npow: int = 7
    p_lo: float = 10.0
    offset: float = 20e6
    nharm: int = 3
    settle_s: float = 0.05
    navg: int = 1
    setup_scope: bool = True
    name: str = "dut"
    notes: str = ""
    autorange_freqs: int = 5

    def freqs(self):
        return np.linspace(self.fstart, self.fstop, self.nf)

    def powers(self):
        return np.linspace(self.pstart, self.pstop, self.npow)

    def check(self):
        P = self.powers()
        if P.max() > B.MAX_DBM["rf"] + 1e-9 or P.min() < B.MIN_DBM["rf"] - 1e-9:
            raise ValueError(f"P_RF must be within {B.MIN_DBM['rf']:+g}..{B.MAX_DBM['rf']:+g} dBm")
        if self.p_lo > B.MAX_DBM["lo"] + 1e-9 or self.p_lo < B.MIN_DBM["lo"] - 1e-9:
            raise ValueError(f"P_LO must be within {B.MIN_DBM['lo']:+g}..{B.MAX_DBM['lo']:+g} dBm")
        F = self.freqs()
        if F.min() - self.offset < 100e3 or F.max() - self.offset > 3e9 or F.max() > 6e9:
            raise ValueError("frequency outside the generator ranges")
        if self.nharm * self.offset > 100e6:
            raise ValueError(f"n*IF = {self.nharm*self.offset/1e6:g} MHz is above the scope's 100 MHz bandwidth")


def noise_phasors(t, v, f_if, nharm):
    """Mean |fitted phasor| at off-bin frequencies near each n*IF: the noise level a tone fit sees."""
    out = np.empty(nharm)
    for n in range(1, nharm + 1):
        out[n - 1] = np.mean([abs(B.harmonic_phasors(t, v, n * f_if + d, 1)[0]) for d in NOISE_OFFSETS_HZ])
    return out


class Result:
    def __init__(self, cfg: ScanConfig):
        self.cfg = cfg
        F, P, N = cfg.freqs(), cfg.powers(), cfg.nharm
        sh = (len(P), len(F))
        self.F, self.P = F, P
        self.ch1 = np.full(sh + (N,), np.nan + 0j)
        self.ch2 = np.full(sh + (N,), np.nan + 0j)
        self.snr1 = np.full(sh + (N,), np.nan)
        self.snr2 = np.full(sh + (N,), np.nan)
        self.vdet = np.full(sh, np.nan)
        self.pdet = np.full(sh, np.nan)
        self.f_if = np.full(sh, np.nan)
        self.over = np.zeros(sh + (2,), bool)
        self.vdiv = np.full((len(P), 2), np.nan)
        self.t_point = np.full(sh, np.nan)

    @property
    def amp_db(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return B.phasor_dbm(self.ch2) - self.pdet[..., None]

    @property
    def phase_deg(self):
        with np.errstate(invalid="ignore"):
            return np.degrees(np.angle(self.ch2 / self.ch1))

    def arrays(self):
        return dict(f_rf=self.F, p_rf=self.P, n=np.arange(1, self.cfg.nharm + 1), ch1=self.ch1, ch2=self.ch2,
                    snr1=self.snr1, snr2=self.snr2, vdet=self.vdet, pdet=self.pdet, f_if=self.f_if,
                    over=self.over, vdiv=self.vdiv, amp_db=self.amp_db, phase_deg=self.phase_deg,
                    t_point=self.t_point)


def plot_maps(res, path=None, fig=None, snr_min=10.0, which=("amp", "phase")):
    """2 x N grid: amp_db (top) and phase_deg (bottom) per harmonic; x = f_RF (GHz), y = P_RF (dBm).
    Phase cells where CH1 or CH2 SNR < snr_min (and unmeasured cells) are left hatched."""
    import matplotlib
    import matplotlib.patches
    if fig is None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(5.2 * res.cfg.nharm, 8.5))
    fig.clf()
    N = res.cfg.nharm
    x, y = res.F / 1e9, res.P
    amp, ph = res.amp_db, res.phase_deg.copy()
    ph[~(np.fmin(res.snr1, res.snr2) >= snr_min)] = np.nan   # either the DUT or the phase reference too weak
    rows = [w for w in ("amp", "phase") if w in which]
    axes = fig.subplots(len(rows), N, squeeze=False, sharex=True, sharey=True)
    for r, w in enumerate(rows):
        for n in range(N):
            ax = axes[r, n]
            ax.set_facecolor("white")          # masked / not-yet-measured cells: hatched
            ax.add_patch(matplotlib.patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="white",
                                                      ec="#b0b0b0", hatch="////", lw=0, zorder=-1))
            if w == "amp":
                z = amp[..., n]
                ok = np.isfinite(z)
                vmin, vmax = (np.nanpercentile(z, 1), np.nanpercentile(z, 99)) if ok.any() else (0, 1)
                m = ax.pcolormesh(x, y, z, shading="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
                fig.colorbar(m, ax=ax, label=f"H{n+1}: P(CH2) − P_det (dB)")
                ax.set_title(f"H{n+1} amplitude (n·IF = {(n+1)*res.cfg.offset/1e6:g} MHz)", fontsize=10)
            else:
                m = ax.pcolormesh(x, y, ph[..., n], shading="nearest", cmap="twilight", vmin=-180, vmax=180)
                fig.colorbar(m, ax=ax, label=f"H{n+1}: ∠CH2 − ∠CH1 (deg)", ticks=[-180, -90, 0, 90, 180])
                ax.set_title(f"H{n+1} phase re reference (hatched: SNR < {snr_min:g} dB)", fontsize=10)
            if n == 0:
                ax.set_ylabel("P_RF (dBm)")
            if r == len(rows) - 1:
                ax.set_xlabel("f_RF (GHz)")
    fig.suptitle(f"bench_v2 {res.cfg.name}: P_LO {res.cfg.p_lo:+g} dBm, IF {res.cfg.offset/1e6:g} MHz "
                 f"(raw, not thru-calibrated)", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def run_scan(cfg: ScanConfig, on_point=None, on_row=None, stop_event: threading.Event = None, log=print,
             outdir=None):
    """Run the 2-D scan. Callbacks: on_point(res, i, j), on_row(res, i). Returns (res, base path).
    Generators are restored (outputs off if they were off) on exit, including on stop or error."""
    cfg.check()
    now = datetime.now()
    outdir = outdir or os.path.join(ROOT, "data", now.strftime("%m%d%Y"), "bench_v2")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"{cfg.name}_{now.strftime('%H%M%S')}")
    res = Result(cfg)
    F, P, N = res.F, res.P, cfg.nharm
    meta = dict(time=now.isoformat(timespec="seconds"), bench="bench_v2", chain=CHAIN, config=asdict(cfg),
                det_cal=B.DET_CAL, power_caps_dBm=B.MAX_DBM, rf_ip=B.RF_IP, lo_ip=B.LO_IP,
                conventions="amp_db = P(CH2_n) at 50 ohm scope input [dBm] - pdet [dBm]; phase_deg = "
                            "angle(CH2_n) - angle(CH1_n); ch1/ch2 complex peak-V phasors; raw (no thru cal)",
                status="running")

    def save():
        np.savez(base + ".npz", **res.arrays())
        json.dump(meta, open(base + "_meta.json", "w"), indent=2, default=str)

    t0 = time.time()
    b = B.BenchV2(P[0], cfg.p_lo, cfg.offset, settle_s=cfg.settle_s)
    try:
        meta["gen_prev"] = b.prev
        meta["idn"] = dict(rf=b.rf.idn, lo=b.lo.idn)
        if cfg.setup_scope:
            b.setup_scope()
        meta["scope"] = b.scope_settings()
        ar_f = np.linspace(cfg.fstart, cfg.fstop, max(2, cfg.autorange_freqs))
        for i, p in enumerate(P):
            if stop_event is not None and stop_event.is_set():
                meta["status"] = "stopped"
                break
            b.set_powers(p)
            vd, pk = b.autorange(ar_f)
            log(f"P_RF {p:+.2f} dBm: V/div CH1 {vd[1]*1e3:g} mV, CH2 {vd[2]*1e3:g} mV")
            for j, f in enumerate(F):
                if stop_event is not None and stop_event.is_set():
                    break
                b.tune(f)
                for attempt in range(4):
                    rs = []
                    for _ in range(cfg.navg):
                        r = b.measure(N, keep_wave=True)
                        r["n1"] = noise_phasors(r["t"], r["v1"], r["f_if"], N)
                        r["n2"] = noise_phasors(r["t"], r["v2"], r["f_if"], N)
                        rs.append(r)
                    over = [any(r["clip1"] for r in rs), any(r["clip2"] for r in rs)]
                    if not any(over):
                        break
                    bumped = [b.bump_range(c) for c, o in zip((1, 2), over) if o]
                    if not all(bumped):
                        break
                res.ch1[i, j] = np.mean([r["ch1"] for r in rs], 0)
                res.ch2[i, j] = np.mean([r["ch2"] for r in rs], 0)
                n1 = np.mean([r["n1"] for r in rs], 0) / np.sqrt(cfg.navg)
                n2 = np.mean([r["n2"] for r in rs], 0) / np.sqrt(cfg.navg)
                res.snr1[i, j] = 20 * np.log10(np.abs(res.ch1[i, j]) / n1)
                res.snr2[i, j] = 20 * np.log10(np.abs(res.ch2[i, j]) / n2)
                res.vdet[i, j] = np.mean([r["vdet"] for r in rs])
                res.pdet[i, j] = float(B.detector_dbm(res.vdet[i, j], f))
                res.f_if[i, j] = np.mean([r["f_if"] for r in rs])
                res.over[i, j] = over
                res.t_point[i, j] = time.time() - t0
                if on_point:
                    on_point(res, i, j)
            res.vdiv[i] = b.vdiv[1], b.vdiv[2]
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
                plot_maps(res, base + ".png")
            except Exception as e:      # a plotting problem must not hide the data
                log(f"plot failed: {e!r}")
    log(f"{meta['status']} in {meta['elapsed_s']:.0f} s; generators off and restored; saved {base}.npz/.png")
    return res, base


def load(path):
    """Rebuild a Result from a saved .npz (+ _meta.json)."""
    path = path[:-4] if path.endswith(".npz") else path
    meta = json.load(open(path + "_meta.json"))
    cfg = ScanConfig(**{k: v for k, v in meta["config"].items() if k in ScanConfig.__dataclass_fields__})
    d = np.load(path + ".npz")
    res = Result(cfg)
    for k in ("ch1", "ch2", "snr1", "snr2", "vdet", "pdet", "f_if", "over", "vdiv", "t_point"):
        if k in d:
            setattr(res, k, d[k])
    res.F, res.P = d["f_rf"], d["p_rf"]
    return res, meta
