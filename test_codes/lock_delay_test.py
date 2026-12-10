"""Would a longer wait help the reference lock? (harmonic-n bench wiring, 11/04/2026)

For each test frequency: park at f - step for PRE_S, make the same step the sweep
makes, then watch the SR830 for OBSERVE_S, alternating LIAS? (latched unlock bit,
cleared on read -> "unlock since the previous read", ~15 ms resolution) and SNAP? X,Y.
Per frequency it reports
    t_lock    first time after the step that the reference stays locked for a full
              settle window (the sweep's acceptance test); inf = never
    hold      fraction of reads after t_lock with no unlock (1 = stays locked)
    ph_drift  phase change from shortly after t_lock to the end (deg)
The sweep currently gives a point 1 s (point_timeout_s) to lock; points with
1 s < t_lock <= OBSERVE_S would be recovered by a longer timeout.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe lock_delay_test.py            # harmonic 2, RF +17 dBm
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe lock_delay_test.py 2 17 1e9 2e9 41
"""
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys as _sys
_sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]  # shared modules live in src/*/
from heterodyne import DATA_DIR, HeterodyneSetup

PRE_S, OBSERVE_S, STEP_HZ = 0.5, 4.0, 5e6
CURRENT_TIMEOUT_S = 1.0


def watch(h, f):
    q = h._q
    h.set_frequency(f - STEP_HZ)
    time.sleep(PRE_S)
    q("LIAS?")
    h.set_frequency(f)
    t0 = h._t_step
    t, unl, xy = [], [], []
    while (now := time.perf_counter()) - t0 < OBSERVE_S:
        u = int(q("LIAS?")) & 8
        x, y = (float(v) for v in q("SNAP? 1,2").split(","))
        t.append(time.perf_counter() - t0); unl.append(bool(u)); xy.append(complex(x, y))
    t, unl, xy = np.array(t), np.array(unl), np.array(xy)
    # first time with no unlock for a full settle window afterwards
    t_lock = math.inf
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + h.settle_s)
        if j < len(t) and not unl[i:j + 1].any():
            t_lock = float(t[i]); break
    out = dict(f_Hz=float(f), t_lock=t_lock, hold=float("nan"), ph_drift=float("nan"),
               R_end=float("nan"), ph_std_end=float("nan"))
    if math.isfinite(t_lock):
        after = t >= t_lock
        out["hold"] = float(1 - unl[after].mean())
        a = after & (t <= t_lock + 0.2)          # just after acquiring lock
        e = t >= OBSERVE_S - 1.0                  # last second
        ok_e = e & ~unl
        if a.any() and ok_e.sum() >= 3:
            out["ph_drift"] = float(np.degrees(np.angle(np.mean(xy[ok_e]) / np.mean(xy[a]))))
            out["R_end"] = float(np.abs(np.mean(xy[ok_e])))
            out["ph_std_end"] = float(np.degrees(np.std(np.angle(xy[ok_e] / np.mean(xy[ok_e])))))
    return out, (t, unl, xy)


def main(harmonic=2, rf_power=17.0, start=1e9, stop=2e9, n=41):
    harmonic, rf_power, start, stop, n = int(harmonic), float(rf_power), float(start), float(stop), int(n)
    freqs = np.linspace(start, stop, n)
    res, traces = [], {}
    with HeterodyneSetup(offset_hz=25e3, lo_offset_power_dbm=15.0, shared_lo=True, step_wait_s=0.1,
                         harmonic=harmonic) as h:
        h.set_lockin(tc_s=0.003, slope_db_oct=24, sensitivity_V=0.02)
        h.set_rf_power(rf_power)
        h.set_frequency(freqs[0] - STEP_HZ, verify=True)
        print(f"harmonic {harmonic}, RF {rf_power:+g} dBm, {n} frequencies {start/1e9:g}-{stop/1e9:g} GHz, "
              f"step {STEP_HZ/1e6:g} MHz, observe {OBSERVE_S:g} s each (settle window {h.settle_s*1e3:.0f} ms)")
        try:
            h.outputs(True)
            time.sleep(0.5)
            for f in freqs:
                r, tr = watch(h, f)
                res.append(r); traces[f] = tr
                tl = "never" if not math.isfinite(r["t_lock"]) else f"{r['t_lock']*1e3:6.0f} ms"
                cls = ("ok (<1 s)" if r["t_lock"] <= CURRENT_TIMEOUT_S else
                       "LONGER WAIT HELPS" if math.isfinite(r["t_lock"]) else "no lock in 4 s")
                print(f"  {f/1e9:.4f} GHz (LO+off {(harmonic*f+25e3)/1e9:.6f}): lock {tl}, hold {r['hold']*100:5.1f} %, "
                      f"phase drift {r['ph_drift']:+6.1f} deg, end phase std {r['ph_std_end']:5.1f} deg  -> {cls}")
        finally:
            h.outputs(False)

    tl = np.array([r["t_lock"] for r in res])
    hold = np.array([r["hold"] for r in res])
    n_ok = int(np.sum(tl <= CURRENT_TIMEOUT_S)); n_help = int(np.sum((tl > CURRENT_TIMEOUT_S) & np.isfinite(tl)))
    n_never = int(np.sum(~np.isfinite(tl)))
    print(f"\nsummary: {n_ok}/{n} lock within the current 1 s, {n_help} lock only after 1-{OBSERVE_S:g} s "
          f"(a longer timeout would recover these), {n_never} never lock within {OBSERVE_S:g} s")
    flick = np.isfinite(tl) & (hold < 0.9)
    if flick.any():
        print(f"{int(flick.sum())} frequencies lock but keep dropping out (hold < 90 %): "
              + ", ".join(f"{freqs[i]/1e9:.3f}" for i in np.flatnonzero(flick)))
    fin = tl[np.isfinite(tl)]
    if len(fin):
        for T in (0.5, 1, 2, 3, 4):
            print(f"  timeout {T:3g} s would accept {int(np.sum(tl <= T))}/{n}")

    out_dir = os.path.join(DATA_DIR, "run2")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"h{harmonic}_rf{rf_power:+g}dBm"
    with open(os.path.join(out_dir, f"lock_delay_test_{tag}.json"), "w") as fh:
        json.dump(dict(harmonic=harmonic, rf_power_dBm=rf_power, observe_s=OBSERVE_S, step_Hz=STEP_HZ,
                       results=res), fh, indent=1, default=float)
    g = freqs / 1e9
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 10))
    tplot = np.where(np.isfinite(tl), tl, OBSERVE_S * 1.25)
    col = np.where(tl <= CURRENT_TIMEOUT_S, "tab:green", np.where(np.isfinite(tl), "tab:orange", "tab:red"))
    ax[0].scatter(g, tplot, c=col, s=28, zorder=3)
    ax[0].axhline(CURRENT_TIMEOUT_S, color="k", ls="--", lw=1, label="current point timeout (1 s)")
    ax[0].axhline(OBSERVE_S, color="0.5", ls=":", lw=1, label=f"observation window ({OBSERVE_S:g} s)")
    ax[0].set_yscale("log"); ax[0].set_ylim(0.05, OBSERVE_S * 1.6)
    ax[0].set_ylabel("Time to first stable lock (s)")
    ax[0].set_title(f"Reference lock after a {STEP_HZ/1e6:g} MHz step, harmonic {harmonic}, RF {rf_power:+g} dBm "
                    f"(green < 1 s, orange 1-{OBSERVE_S:g} s, red = never, plotted at top)")
    ax[0].legend(fontsize=8, loc="center left")
    ax[1].bar(g, np.nan_to_num(hold) * 100, width=(g[1] - g[0]) * 0.8, color=col)
    ax[1].axhline(90, color="k", ls=":", lw=1)
    ax[1].set_ylabel("Stays locked after\nfirst lock (%)"); ax[1].set_ylim(0, 105)
    ax[2].plot(g, [r["ph_drift"] for r in res], "o-", ms=4, label="phase drift: last 1 s vs first 0.2 s after lock")
    ax[2].plot(g, [r["ph_std_end"] for r in res], "s", ms=4, label="phase std in the last 1 s")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_ylabel("deg"); ax[2].set_xlabel("RF frequency (GHz)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    png = os.path.join(out_dir, f"lock_delay_test_{tag}.png")
    fig.savefig(png, dpi=120)
    plt.close(fig)
    print("saved", png)


if __name__ == "__main__":
    main(*sys.argv[1:])
