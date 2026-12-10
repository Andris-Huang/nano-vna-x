"""bench_v3 views (used by test_codes/bench_v3_gui.py; each takes a matplotlib Figure and redraws it).

    draw_channel(fig, pt, ch, nsel)   time-domain IF + FFT amplitude (dBm) + FFT phase (absolute and relative)
    draw_raw(fig, pt)                 unwindowed full-span FFT of CH1/CH2/CH3, amplitude + phase, unmasked
    draw_harm_vs_f(fig, res, i, j, n) selected harmonic vs f_RF at the selected P_RF (all powers faint)
    draw_live_history(fig, hist, n)   live mode: selected harmonic and P_det vs time
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import numpy as np

import bench_v2 as B
import bench_v3_scan as V

CH_NAME = {1: "Reference (CH1)", 2: "DUT (CH2)", 3: "Detector (CH3)"}
CH_COLOR = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c"}
REL_TEXT = {1: "relative: ∠CH1 − (f/f_IF)·∠CH1₁", 2: "relative: ∠CH2 − ∠CH1 (harmonic phase reference)"}


def _empty(fig, msg):
    fig.clf()
    fig.text(0.5, 0.5, msg, ha="center", va="center", color="#777", fontsize=12)


def _stim(pt):
    lo = f"f_LO {pt['f_lo']/1e9:.4f} GHz, " if pt.get("f_lo") else ""
    return (f"{V.METHODS.get(pt.get('method', 'harmonic'))}: f_RF {pt['f_rf']/1e9:.4f} GHz, {lo}"
            f"P_RF {pt['p_rf']:+.2f} dBm, P_LO {pt['p_lo']:+.2f} dBm, IF {pt.get('cap_f_if', pt['f_if'])/1e6:.4f} MHz")


def _marks(pt):
    """(harmonic n, IF frequency) of the tones that hold harmonics in this record, and the plot span."""
    f_if = pt.get("cap_f_if", pt["f_if"])
    if pt.get("method") == "heterodyne":
        return [(pt["cap_n"], f_if)], 3.6 * f_if
    N = len(pt["ch1"])
    return [(n, n * f_if) for n in range(1, N + 1)], (N + 0.6) * f_if


def draw_channel(fig, pt, ch, nsel, sp=None, window="flattop", mask_db=15.0, tspan=0.25e-6):
    """ch 1 or 2. nsel: selected harmonic (1-based) or 0 for none highlighted."""
    if pt is None or pt.get("t") is None:
        _empty(fig, "no waveform for this point" + ("" if pt is None else
               "\n(key-data-only scan, or not measured yet)"))
        return
    sp = sp or V.spectra(pt, window)
    fig.clf()
    ax_t, ax_a, ax_p = fig.subplots(3, 1, gridspec_kw=dict(height_ratios=[1, 1.2, 1.2]))
    t, v = pt["t"], pt["v"][ch]
    het = pt.get("method") == "heterodyne"
    marks, fmax = _marks(pt)
    f_if = pt.get("cap_f_if", pt["f_if"])
    col = CH_COLOR[ch]

    # time domain, +-tspan/2 around the trigger
    m = np.abs(t) <= tspan / 2
    if m.sum() < 10:
        m = slice(0, min(len(t), 2000))
    ax_t.plot(t[m] * 1e6, v[m] * 1e3, color=col, lw=1)
    vd = pt["vdiv"][ch - 1] if pt.get("vdiv") is not None else np.nan
    if np.isfinite(vd):
        for s in (-4, 4):
            ax_t.axhline(s * vd * 1e3, color="#999", ls=":", lw=0.8)
    ax_t.set_xlabel("t re trigger (µs)")
    ax_t.set_ylabel("V (mV)")
    clip = pt["over"][ch - 1] if pt.get("over") is not None else False
    ax_t.set_title(f"{CH_NAME[ch]} IF, time domain ({tspan*1e6:g} µs window; dotted = screen edge"
                   + (", CLIPPED" if clip else "") + ")", fontsize=10, color="#c00" if clip else "k")

    # spectrum
    f = sp["f"]
    k = f <= fmax
    dbm = sp[f"dbm{ch}"]
    ax_a.plot(f[k] / 1e6, dbm[k], color=col, lw=0.9)
    floor = float(np.median(dbm[k][f[k] > 0.2 * f_if]))
    ax_a.axhline(floor + mask_db, color="#999", ls="--", lw=0.8)
    c = pt[f"ch{ch}"]
    pdb = B.phasor_dbm(np.abs(c))
    for n, fm in marks:
        sel = n == nsel
        for ax in (ax_a, ax_p):
            ax.axvline(fm / 1e6, color="orange" if sel else "#ccc", lw=2.5 if sel else 0.8, zorder=0)
        ax_a.plot(fm / 1e6, pdb[n - 1], "*", ms=12 if sel else 8, color="k", zorder=5)
        ax_a.annotate(f"H{n}", (fm / 1e6, pdb[n - 1]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax_a.set_ylabel("dBm (50 Ω)")
    ax_a.set_xlim(0, fmax / 1e6)
    lo = np.nanmin(dbm[k][f[k] > 0.2 * f_if]) - 5
    ax_a.set_ylim(lo, max(np.nanmax(dbm[k]), np.nanmax(pdb) if np.isfinite(pdb).any() else lo) + 8)
    ax_a.set_title(f"FFT amplitude ({window}); ★ = harmonic fit; dashed = phase mask "
                   f"(floor + {mask_db:g} dB)", fontsize=10)

    # phase: absolute and relative at every bin in the span; bins above the mask are drawn bold
    good = k & (dbm > floor + mask_db)
    weak = k & ~good
    rel = sp[f"rel{ch}"]
    ax_p.plot(f[weak] / 1e6, sp[f"ph{ch}"][weak], ".", ms=2, color="#bbb", zorder=1)
    ax_p.plot(f[weak] / 1e6, rel[weak], ".", ms=2, color=col, alpha=0.3, zorder=1)
    ax_p.plot(f[good] / 1e6, sp[f"ph{ch}"][good], "o", ms=4, mfc="none", color="#555",
              label="absolute (re trigger)")
    rel_txt = REL_TEXT[ch] if not (het and ch == 1) else "relative: ∠CH1 − (f/f_IF)·∠CH1(IF tone)"
    ax_p.plot(f[good] / 1e6, rel[good], "s", ms=4, color=col, label=rel_txt)
    a_abs = np.degrees(np.angle(c))
    if ch == 2:
        a_rel = np.asarray(pt["phase_deg"])
    elif het:                     # CH1 re its own IF tone: 0 at the tone
        a_rel = np.zeros(len(c))
    else:
        a_rel = np.asarray(pt["phase_ref_deg"])
    xs = np.array([fm for _, fm in marks]) / 1e6
    idx = [n - 1 for n, _ in marks]
    ax_p.plot(xs, a_abs[idx], "*", ms=11, color="#555", mec="k")
    ax_p.plot(xs, a_rel[idx], "*", ms=11, color=col, mec="k")
    ax_p.set_ylim(-190, 190)
    ax_p.set_yticks([-180, -90, 0, 90, 180])
    ax_p.set_xlim(0, fmax / 1e6)
    ax_p.set_xlabel("IF frequency (MHz)")
    ax_p.set_ylabel("phase (deg)")
    ax_p.legend(loc="lower right", fontsize=8)
    ax_p.set_title("FFT phase, all bins (faint = below the mask, i.e. noise); ★ = harmonic fit", fontsize=10)

    if 1 <= nsel <= len(c):
        i = nsel - 1
        snr = pt[f"snr{ch}"][i]
        fig.suptitle(f"{CH_NAME[ch]}  |  H{nsel}: {pdb[i]:+.2f} dBm, ∠abs {a_abs[i]:+.1f}°, "
                     f"∠rel {a_rel[i]:+.1f}°, SNR {snr:.0f} dB\n{_stim(pt)}", fontsize=10)
    else:
        fig.suptitle(f"{CH_NAME[ch]}  |  {_stim(pt)}", fontsize=10)
    fig.tight_layout()


def draw_raw(fig, pt, sp=None):
    if pt is None or pt.get("t") is None:
        _empty(fig, "no waveform for this point")
        return
    sp = sp or V.spectra(pt)
    fig.clf()
    ax_a, ax_p = fig.subplots(2, 1, sharex=True)
    f = sp["f"] / 1e6
    for c in V.CHANS:
        if f"raw_dbm{c}" not in sp:
            continue
        lab = CH_NAME[c] + (" (1 MΩ: 50-Ω-equivalent dBm)" if c == 3 else "")
        ax_a.plot(f, sp[f"raw_dbm{c}"], color=CH_COLOR[c], lw=0.6, alpha=0.85, label=lab)
        ax_p.plot(f, sp[f"raw_ph{c}"], ".", ms=1, color=CH_COLOR[c], alpha=0.5)
    for _, fm in _marks(pt)[0]:
        for ax in (ax_a, ax_p):
            ax.axvline(fm / 1e6, color="#ccc", lw=0.8, zorder=0)
    ax_a.set_ylabel("dBm (50 Ω)")
    ax_a.legend(fontsize=8, loc="upper right")
    ax_a.set_title("Raw FFT: no window (rect), full span DC – fs/2, all bins, nothing masked", fontsize=10)
    ax_p.set_ylabel("phase re trigger (deg)")
    ax_p.set_yticks([-180, -90, 0, 90, 180])
    ax_p.set_xlabel("frequency (MHz)")
    ax_p.set_xlim(0, f[-1])
    fig.suptitle(_stim(pt) + f", {len(pt['t'])} points, fs {1/(pt['t'][1]-pt['t'][0])/1e9:g} GSa/s",
                 fontsize=10)
    fig.tight_layout()


def draw_harm_vs_f(fig, res, i, j, n, snr_min=10.0):
    """Selected harmonic n (1-based) vs f_RF: amplitude, phase re reference, phase re n*CH1_1, P_det."""
    fig.clf()
    axs = fig.subplots(4, 1, sharex=True)
    x = res.F / 1e9
    amp, ph, xp = res.amp_db[..., n - 1], res.phase_deg[..., n - 1], res.phase_xp_deg[..., n - 1]
    bad = ~(np.fmin(res.snr1[..., n - 1], res.snr2[..., n - 1]) >= snr_min)
    ph, xp = np.where(bad, np.nan, ph), np.where(bad, np.nan, xp)
    for k in range(len(res.P)):
        sel = k == i
        kw = dict(color="C3" if sel else "#bbb", lw=2 if sel else 0.7, zorder=3 if sel else 1,
                  label=f"P_RF {res.P[k]:+.1f} dBm" if sel else None)
        axs[0].plot(x, amp[k], **kw)
        axs[1].plot(x, ph[k], **kw)
        axs[2].plot(x, xp[k], **kw)
        axs[3].plot(x, res.pdet[k], **kw)
    for ax in axs:
        ax.axvline(x[j], color="orange", lw=1)
    axs[0].set_ylabel(f"H{n}: P(CH2)−P_det (dB)")
    axs[1].set_ylabel("∠CH2ₙ − ∠CH1ₙ (°)")
    axs[2].set_ylabel("∠CH2ₙ − n∠CH1₁ (°)")
    axs[3].set_ylabel("P_det (dBm)")
    for ax in axs[1:3]:
        ax.set_ylim(-190, 190); ax.set_yticks([-180, -90, 0, 90, 180])
    axs[3].set_xlabel("f_RF (GHz)")
    if res.cfg.method == "heterodyne":
        axs[2].text(0.5, 0.5, "not defined for heterodyne (each harmonic has its own LO phase)",
                    transform=axs[2].transAxes, ha="center", va="center", color="#777")
    axs[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"{V.METHODS[res.cfg.method]}: H{n} vs frequency at P_RF {res.P[i]:+.2f} dBm (bold; other powers grey; phases masked "
                 f"where SNR < {snr_min:g} dB; raw, not thru-calibrated)", fontsize=10)
    fig.tight_layout()


def draw_live_history(fig, hist, n):
    """hist: list of live point dicts (oldest first)."""
    if not hist:
        _empty(fig, "live history appears here")
        return
    fig.clf()
    axs = fig.subplots(4, 1, sharex=True)
    t0 = hist[0]["time"]
    t = np.array([p["time"] - t0 for p in hist])
    nn = [min(n, len(p["ch1"])) - 1 for p in hist]
    get = lambda k: np.array([p[k][m] if np.ndim(p[k]) else p[k] for p, m in zip(hist, nn)])
    axs[0].plot(t, get("amp_db"), ".-", color="C3"); axs[0].set_ylabel(f"H{n}: P(CH2)−P_det (dB)")
    axs[1].plot(t, get("phase_deg"), ".-", color="C3"); axs[1].set_ylabel("∠CH2ₙ − ∠CH1ₙ (°)")
    axs[2].plot(t, get("phase_xp_deg"), ".-", color="C1"); axs[2].set_ylabel("∠CH2ₙ − n∠CH1₁ (°)")
    axs[3].plot(t, get("pdet"), ".-", color="C2"); axs[3].set_ylabel("P_det (dBm)")
    axs[3].set_xlabel("time (s)")
    last = hist[-1]
    fig.suptitle(f"Live H{n} history (last {len(hist)} captures) | {_stim(last)}", fontsize=10)
    fig.tight_layout()
