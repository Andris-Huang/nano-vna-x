"""De-embed the random 36-deg phase jumps from heterodyne sweeps (11/03/2026).

Each MXG retune adds k*36 deg (k = 0..9, random) to the measured phase. So at every
frequency the true phase is one of the 10 candidates  measured + k*36 deg.
The most likely curve is the choice of k per point that makes the curve smoothest
(minimum change of slope, Viterbi search), with a small prior toward small slope.

Inherent ambiguity: adding 36 deg * n to the n-th point is also perfectly smooth,
so the linear phase slope (electrical delay) is only known modulo 36 deg per
frequency step (5 MHz -> 7.2 deg/MHz -> 20 ns), and the absolute phase modulo 36 deg.
The minimum-|slope| solution is shown.

    python analysis_phase_deembed.py            # short run 2 (vs run 1) and open (vs short run 2)
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os

import matplotlib.pyplot as plt
import numpy as np

from heterodyne import load_sweep

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "11032026")
SHORT2 = os.path.join(D, "s11_short_bgsub_run2_freqsweep_1-2GHz_rf-10dBm_194200.csv")
SHORT1 = os.path.join(D, "s11_short_bgsub_run1_freqsweep_1-2GHz_rf-10dBm_193918.csv")
OPEN = os.path.join(D, "s11_open_locked_freqsweep_1-2GHz_rf-10dBm_195300.csv")
Q = 36.0          # phase quantum (deg)
STEP_HZ = 5e6     # sweep step
LAMBDA = 1e-3     # weak prior toward small slope (breaks the slope ambiguity)
BANDS = ((1.0e9, 1.44e9), (1.47e9, 2.0e9))  # either side of the 1.44-1.47 GHz no-lock gap


def mod_q(d):
    """Reduce to (-Q/2, Q/2]."""
    return np.degrees(np.angle(np.exp(1j * (360 / Q) * np.radians(d)))) / (360 / Q)


def load(path):
    rows = load_sweep(path)
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array(["ref_" in r["flags"] for r in rows])
    p = np.array([r["phase_deg"] for r in rows], float); p[bad] = np.nan
    a = np.array([r["R_dBV"] for r in rows], float); a[bad] = np.nan
    return f, p, a


def deembed(f, p):
    """Return the most likely unwrapped phase (NaN where no data) via Viterbi."""
    ok = ~np.isnan(p)
    fv, rv = f[ok], mod_q(p[ok])
    steps = np.round(np.diff(fv) / STEP_HZ).astype(int)        # 1, or more across gaps
    d = mod_q(np.diff(rv))                                      # minimal change, (-18, 18]
    cands = [d[j] + Q * np.arange(-3 * s, 3 * s + 1) for j, s in enumerate(steps)]
    slopes = [c / s for c, s in zip(cands, steps)]              # deg per step
    cost = LAMBDA * slopes[0] ** 2
    back = []
    for j in range(1, len(slopes)):
        trans = (slopes[j][None, :] - slopes[j - 1][:, None]) ** 2 + cost[:, None]
        idx = np.argmin(trans, axis=0)
        back.append(idx)
        cost = trans[idx, np.arange(len(slopes[j]))] + LAMBDA * slopes[j] ** 2
    choice = [int(np.argmin(cost))]
    for idx in reversed(back):
        choice.append(int(idx[choice[-1]]))
    choice.reverse()
    D_sel = np.array([cands[j][c] for j, c in enumerate(choice)])
    phi_v = rv[0] + np.concatenate([[0.0], np.cumsum(D_sel)])
    out = np.full(len(f), np.nan); out[ok] = phi_v
    return out


def deembed_local(f, p, half_win=10):
    """Remove the k*36-deg jumps by following a local phase slope.

    10*phase is free of the jumps, so the local slope (deg/step, mod 36) is the
    circular mean of exp(j*10*dphi) over +-half_win steps. That slope is unwrapped
    along frequency (kept continuous, starting on the minimum-|slope| branch), and
    each step is resolved to the 36-deg branch closest to it. Works when the slope
    sits near the +-18 deg edge or drifts across the band, where deembed()'s global
    smoothest-path search can slide between branches. Same inherent ambiguity:
    slope mod 36 deg/step (20 ns at 5 MHz), offset mod 36 deg.
    Returns (unwrapped phase, local slope deg/step, per-step residual deg)."""
    ok = ~np.isnan(p)
    fv, pv = f[ok], p[ok]
    steps = np.round(np.diff(fv) / STEP_HZ).astype(int)
    d = mod_q(np.diff(pv)) / steps                      # per-step change, one branch
    z = np.exp(1j * np.radians(10 * d))
    n = len(d)
    s10 = np.array([np.angle(z[max(0, k - half_win): k + half_win + 1].mean()) for k in range(n)])
    slope = np.degrees(np.unwrap(s10)) / 10             # continuous local slope, deg/step
    slope -= Q * np.round(np.median(slope) / Q)          # minimum-|slope| branch overall
    D = steps * slope + mod_q(np.diff(pv) - steps * slope)
    resid = mod_q(np.diff(pv) - steps * slope)
    out = np.full(len(f), np.nan)
    out[ok] = pv[0] + np.concatenate([[0.0], np.cumsum(D)])
    sl = np.full(len(f), np.nan); sl[np.flatnonzero(ok)[1:]] = slope
    rs = np.full(len(f), np.nan); rs[np.flatnonzero(ok)[1:]] = resid
    return out, sl, rs


def deembed_anchored(f, p, target=180.0, lam=0.01, kmax=3):
    """Remove k*36 jumps from a phase that should stay near `target` (e.g. open
    relative to short: 180 deg if the source match is moderate). Viterbi over the
    branches target + mod36(p - target) + k*36, |k| <= kmax, with cost
    sum (step change)^2 / steps + lam * (phase - target)^2. Ripple of a few tens
    of degrees is cheap; a sustained 36-deg slip (drift) is not."""
    ok = ~np.isnan(p)
    fv, pv = f[ok], p[ok]
    steps = np.maximum(np.round(np.diff(fv) / STEP_HZ), 1)
    ks = Q * np.arange(-kmax, kmax + 1)
    cand = target + mod_q(pv - target)[:, None] + ks[None, :]
    cost = lam * (cand[0] - target) ** 2
    back = []
    for j in range(1, len(pv)):
        trans = (cand[j][None, :] - cand[j - 1][:, None]) ** 2 / steps[j - 1] + cost[:, None]
        idx = np.argmin(trans, axis=0)
        back.append(idx)
        cost = trans[idx, np.arange(len(ks))] + lam * (cand[j] - target) ** 2
    ch = [int(np.argmin(cost))]
    for idx in reversed(back):
        ch.append(int(idx[ch[-1]]))
    ch.reverse()
    out = np.full(len(f), np.nan)
    out[ok] = cand[np.arange(len(pv)), ch]
    return out


def ripple(f, y, win_hz=150e6):
    n = int(round(win_hz / (f[1] - f[0]))) | 1
    tr = np.array([np.nanmean(y[max(0, i - n // 2): i + n // 2 + 1]) for i in range(len(y))])
    return y - tr


def lag_corr(a, b, lag):
    n = len(a)
    x = a[max(0, -lag): n - max(0, lag)]; y = b[max(0, lag): n - max(0, -lag)]
    m = ~(np.isnan(x) | np.isnan(y))
    return np.corrcoef(x[m], y[m])[0, 1]


def analyze(target, ref, t_label, r_label, out_png, expect_offset=0.0):
    """De-embed `target`; compare with `ref` de-embedded the same way.
    expect_offset: ideal phase difference target - ref (e.g. 180 for open vs short)."""
    f, pt, at = load(target)
    _, pr, _ = load(ref)
    ut, ur = deembed(f, pt), deembed(f, pr)
    ur = ur + np.round(np.nanmedian(ut - ur) / Q) * Q          # align ref by whole 36-deg steps
    ok = ~np.isnan(ut)
    fit = np.polyfit(f[ok], ut[ok], 1)
    tau_ns = -fit[0] / 360 * 1e9
    lin = np.polyval(fit, f)
    res = ut - lin
    amp_rip, ph_rip = ripple(f, at), ripple(f, ut)
    diff = ut - ur

    print(f"\n=== {t_label} (compared with {r_label}) ===")
    print(f"slope {fit[0]*1e6:+.3f} deg/MHz -> delay {tau_ns:+.2f} ns (equally consistent: {tau_ns:+.2f} + n x 20 ns)")
    print(f"phase minus straight line: p-p {np.nanmax(res)-np.nanmin(res):.1f} deg, rms {np.nanstd(res):.1f} deg")
    for lo, hi in BANDS:
        s = (f >= lo) & (f <= hi)
        print(f"{t_label} - {r_label}, {lo/1e9:.2f}-{hi/1e9:.2f} GHz: mean {np.nanmean(diff[s]):+.1f} deg "
              f"(= {np.nanmean(diff[s])/Q:+.2f} x 36), std {np.nanstd(diff[s]):.1f} deg")
    print("corr(amplitude ripple, phase ripple) vs phase shift: " +
          ", ".join(f"{lag*5:+d} MHz {lag_corr(amp_rip, ph_rip, lag):+.2f}" for lag in range(-3, 4)))
    for lo, hi in ((1.0e9, 1.35e9), (1.56e9, 2.0e9)):
        s = (f >= lo) & (f <= hi)
        app = np.nanmax(amp_rip[s]) - np.nanmin(amp_rip[s]); g_ = 10 ** (app / 20)
        exp_pp = 2 * np.degrees(np.arcsin((g_ - 1) / (g_ + 1)))
        print(f"{lo/1e9:.2f}-{hi/1e9:.2f} GHz: amplitude ripple p-p {app:.2f} dB -> expected phase ripple p-p "
              f"~{exp_pp:.0f} deg; measured {np.nanmax(ph_rip[s])-np.nanmin(ph_rip[s]):.0f} deg")

    g = f / 1e9
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 15),
                           gridspec_kw={"height_ratios": [1.3, 0.8, 1.2, 0.9]})
    cand = (pt[:, None] + Q * np.arange(10)[None, :] + 180) % 360 - 180
    ax[0].plot(np.repeat(g[:, None], 10, axis=1), cand, ".", color="0.75", ms=2.5)
    ax[0].plot([], [], ".", color="0.75", label="all 10 candidates (measured + k x 36 deg)")
    ax[0].plot(g, (ut + 180) % 360 - 180, ".", color="tab:blue", ms=4, label="most-likely choice (wrapped)")
    ax[0].plot(g, pt, "o", color="tab:red", ms=2.5, label=f"measured, {t_label}")
    ax[0].set_ylim(-180, 180); ax[0].set_yticks(range(-180, 181, 36))
    ax[0].set_ylabel("Phase (deg)")
    ax[0].set_title(f"{t_label}: every possible 36-deg jump at each point")
    ax[0].legend(fontsize=8, loc="upper right", ncol=3)

    ax[1].plot(g, mod_q(pt), ".-", color="tab:red", ms=3, lw=0.6, label=t_label)
    ax[1].plot(g, mod_q(pr - expect_offset), "x", color="tab:orange", ms=3,
               label=r_label + (f" (+{expect_offset:g} deg)" if expect_offset else ""))
    ax[1].set_ylim(-18, 18); ax[1].set_yticks([-18, -9, 0, 9, 18])
    ax[1].set_ylabel("Phase mod 36 (deg)")
    ax[1].set_title("What survives the random jumps: phase modulo 36 deg")
    ax[1].legend(fontsize=8)

    ax[2].plot(g, ut, "-", color="tab:blue", lw=1.5, label=f"most-likely phase, {t_label}")
    ax[2].plot(g, ur, "--", color="tab:orange", lw=1.0, label=f"same method, {r_label} (aligned by k x 36)")
    ax[2].plot(g, lin, ":", color="k", lw=1, label=f"linear fit: {tau_ns:+.1f} ns (+ n x 20 ns)")
    ax[2].set_ylabel("Unwrapped phase (deg)")
    ax[2].set_title("Most-likely true phase (minimum-slope solution; slope ambiguous by n x 7.2 deg/MHz, offset by k x 36 deg)")
    ax[2].legend(fontsize=8)

    ax[3].plot(g, res, "-", color="tab:blue", lw=1.3, label="phase minus linear fit")
    ax3b = ax[3].twinx()
    ax3b.plot(g, amp_rip, "-", color="tab:red", lw=0.9, alpha=0.7, label="amplitude ripple")
    ax3b.set_ylabel("Amplitude ripple (dB)", color="tab:red")
    ax[3].set_ylabel("Phase residual (deg)", color="tab:blue")
    ax[3].set_xlabel("Frequency (GHz)")
    ax[3].set_title("Consistency check: phase ripple vs amplitude ripple")
    h1, l1 = ax[3].get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels()
    ax[3].legend(h1 + h2, l1 + l2, fontsize=8)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print("saved", out_png)
    return f, ut, ur, at


def unwrap_gaps(f, p, half_win=10):
    """Plain unwrap for jump-free phase (shared-LO setup). Each step is resolved to
    the 360-deg branch nearest the local slope (median single-step change over
    +-half_win steps), so gaps of several steps are bridged by the slope instead of
    blindly. Returns (unwrapped phase, local slope deg/step)."""
    ok = ~np.isnan(p)
    fv, pv = f[ok], p[ok]
    steps = np.round(np.diff(fv) / (f[1] - f[0])).astype(int)
    d = (np.diff(pv) + 180) % 360 - 180
    single = np.where(steps == 1, d, np.nan)
    slope = np.array([np.nanmedian(single[max(0, k - half_win): k + half_win + 1]) for k in range(len(d))])
    D = steps * slope + ((np.diff(pv) - steps * slope + 180) % 360 - 180)
    out = np.full(len(f), np.nan)
    out[ok] = pv[0] + np.concatenate([[0.0], np.cumsum(D)])
    sl = np.full(len(f), np.nan); sl[np.flatnonzero(ok)[1:]] = slope
    return out, sl


if __name__ == "__main__":
    analyze(SHORT2, SHORT1, "short run 2", "short run 1",
            os.path.join(D, "short_run2_phase_deembed.png"))
    f, uo, us, ao = analyze(OPEN, SHORT2, "open", "short run 2",
                            os.path.join(D, "open_phase_deembed.png"), expect_offset=180.0)
    # open vs short: ideal difference 180 deg = 5 x 36, invisible mod 36; ripple should flip sign
    _, _, a_s = load(SHORT2)
    d = uo - us
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    ax[0].plot(f / 1e9, d - np.nanmedian(d), color="tab:purple", lw=1.3,
               label="open - short, de-embedded (median removed)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("Phase difference (deg)")
    ax[0].set_title("Open vs short after de-embedding (ideal: constant, = 180 deg mod 36)")
    ax[0].legend(fontsize=8)
    ax[1].plot(f / 1e9, ripple(f, uo), color="tab:blue", lw=1.2, label="open phase ripple")
    ax[1].plot(f / 1e9, ripple(f, us), color="tab:red", lw=1.2, label="short phase ripple")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("Phase ripple (deg)"); ax[1].set_xlabel("Frequency (GHz)")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(D, "open_vs_short_phase_deembed.png")
    fig.savefig(out, dpi=120)
    m = ~(np.isnan(ripple(f, uo)) | np.isnan(ripple(f, us)))
    print(f"\nopen vs short ripple correlation: phase {np.corrcoef(ripple(f, uo)[m], ripple(f, us)[m])[0, 1]:+.2f}, "
          f"amplitude {np.corrcoef(ripple(f, ao)[m & ~np.isnan(ripple(f, a_s))], ripple(f, a_s)[m & ~np.isnan(ripple(f, a_s))])[0, 1]:+.2f}")
    print("saved", out)
