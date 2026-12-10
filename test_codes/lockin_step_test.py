"""One-time step-response check: how fast does the SR830 phase settle after a
coordinated frequency step of the heterodyne setup, and does the reference stay
locked for small steps?

Method: the SR830 internal buffer records CH1 = R and CH2 = theta at 512 Hz while
all three generators are stepped by df (exactly like a sweep point). LIAS? is
polled over GPIB in parallel to timestamp reference-unlock events. The lock-in's
buffer/display settings are saved and restored afterwards; RF is switched off at
the end.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe lockin_step_test.py
"""
import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np

import sys as _sys
_sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]  # shared modules live in src/*/
from heterodyne import DATA_DIR, HeterodyneSetup

F0 = 1.2e9
STEPS_HZ = [1e3, 1e4, 1e5, 1e6, 5e6, 5e7]  # 5 MHz = the 201-point sweep step
PRE_S, POST_S = 0.10, 0.60
SRATE_IDX, SRATE_HZ = 13, 512.0             # SRAT 13 = 512 Hz


def wrap(d):
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def capture_step(h, f_from, f_to):
    q, w = h._q, h.lockin.write
    h.set_frequency(f_from)
    time.sleep(0.5)                       # well settled at the start frequency
    w("REST"); q("LIAS?")
    # buffer sample 0 is taken when the SR830 processes STRT, i.e. at the end of the
    # GPIB write, not when we start sending it; then confirm it is running
    w("STRT"); t_start = time.perf_counter()
    q("SPTS?")
    unlock_t = []
    while time.perf_counter() - t_start < PRE_S:
        if int(q("LIAS?")) & 8:
            unlock_t.append(time.perf_counter() - t_start)
    # the step itself: same order as HeterodyneSetup.set_frequency
    targets = tuple((g, f) for g, f in ((h.lo, f_to), (h.lo_offset, getattr(h, "harmonic", 1) * f_to + h.offset_hz), (h.rf, f_to))
                    if g is not None)
    for g, f in targets:
        g.write(f":FREQ {f:.6f} Hz")
    t_step = time.perf_counter() - t_start
    for g, _ in targets:
        g.query("*OPC?")
    t_opc = time.perf_counter() - t_start
    while time.perf_counter() - t_start < PRE_S + POST_S:
        if int(q("LIAS?")) & 8:
            unlock_t.append(time.perf_counter() - t_start)
    w("PAUS")
    n = int(q("SPTS?"))
    r = np.array([float(v) for v in q(f"TRCA? 1,0,{n}").strip(",").split(",")])
    th = np.array([float(v) for v in q(f"TRCA? 2,0,{n}").strip(",").split(",")])
    t = np.arange(n) / SRATE_HZ - t_step  # 0 = moment the step commands went out
    return {"t": t, "R": r, "theta": th, "unlock_t": np.array(unlock_t) - t_step,
            "t_opc": t_opc - t_step, "df": f_to - f_from}


def settle_metrics(c):
    t, r, th = c["t"], c["R"], c["theta"]
    tail = t > t[-1] - 0.10
    th_f = math.degrees(math.atan2(np.mean(np.sin(np.radians(th[tail]))),
                                   np.mean(np.cos(np.radians(th[tail])))))
    r_f = np.mean(r[tail])
    err = wrap(th - th_f)
    post = t >= 0

    def settled(bad):  # time after the step of the last sample outside tolerance
        idx = np.where(post & bad)[0]
        return 0.0 if len(idx) == 0 else float(t[idx[-1]] + 1 / SRATE_HZ)

    noise = float(np.std(err[tail]))
    th_pre = th[t < -0.005]
    jump = float(wrap(th_f - math.degrees(math.atan2(np.mean(np.sin(np.radians(th_pre))),
                                                     np.mean(np.cos(np.radians(th_pre)))))))
    return {"theta_final": th_f, "R_final": r_f, "phase_jump": jump, "phase_noise": noise,
            "t_phase_1deg": settled(np.abs(err) > 1.0),
            "t_phase_0.2deg": settled(np.abs(err) > max(0.2, 3 * noise)),
            "t_R_1pct": settled(np.abs(r - r_f) > 0.01 * r_f),
            "unlocked": bool(len(c["unlock_t"]) and (c["unlock_t"] >= -0.002).any()),
            "unlock_last": float(c["unlock_t"].max()) if len(c["unlock_t"]) else None,
            "t_opc": c["t_opc"]}


def main(shared_lo=False, rf_power=-10, offset_hz=25e3, lo_offset_power=10.0, tag=""):
    results = []
    with HeterodyneSetup(offset_hz=offset_hz, shared_lo=shared_lo,
                         lo_offset_power_dbm=lo_offset_power) as h:
        q, w = h._q, h.lockin.write
        saved = {k: q(k + "?") for k in ("SRAT", "SEND", "TSTR")}
        saved["DDEF 1"] = q("DDEF? 1"); saved["DDEF 2"] = q("DDEF? 2")
        print("lock-in settings saved:", saved,
              f"| TC {h.tc_s*1e3:g} ms, settle window {h.settle_s*1e3:.0f} ms")
        try:
            w("DDEF 1,1,0"); w("DDEF 2,1,0")       # CH1 = R, CH2 = theta
            w(f"SRAT {SRATE_IDX}"); w("SEND 0"); w("TSTR 0")
            h.set_rf_power(rf_power)
            h.set_frequency(F0, verify=True)
            h.outputs(True)
            time.sleep(1.0)
            for df in STEPS_HZ:
                for f_from, f_to in ((F0, F0 + df), (F0 + df, F0)):
                    c = capture_step(h, f_from, f_to)
                    m = settle_metrics(c)
                    results.append((c, m))
                    last = "" if m["unlock_last"] is None else f" (last {m['unlock_last']*1e3:5.1f} ms)"
                    print(f"df {c['df']:+11.0f} Hz: unlock {'YES' if m['unlocked'] else 'no '}{last}"
                          f" | gens done {m['t_opc']*1e3:5.1f} ms | phase jump {m['phase_jump']:+7.1f} deg"
                          f" | settle: phase<1deg {m['t_phase_1deg']*1e3:5.1f} ms,"
                          f" phase<{max(0.2, 3*m['phase_noise']):.2f}deg {m['t_phase_0.2deg']*1e3:5.1f} ms,"
                          f" R<1% {m['t_R_1pct']*1e3:5.1f} ms | noise {m['phase_noise']:.3f} deg")
        finally:
            h.outputs(False)
            w(f"SRAT {saved['SRAT']}"); w(f"SEND {saved['SEND']}"); w(f"TSTR {saved['TSTR']}")
            w(f"DDEF 1,{saved['DDEF 1']}"); w(f"DDEF 2,{saved['DDEF 2']}")
            w("REST")
            print("lock-in settings restored")
        settle_s = h.settle_s
    plot(results, settle_s, tag)
    summary = [{k: v for k, v in m.items()} | {"df_Hz": c["df"]} for c, m in results]
    with open(os.path.join(DATA_DIR, f"lockin_step_test{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


def plot(results, settle_s, tag=""):
    os.makedirs(DATA_DIR, exist_ok=True)
    ups = [(c, m) for c, m in results if c["df"] > 0]
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for i, (c, m) in enumerate(ups):
        col = cmap(i / max(1, len(ups) - 1))
        lab = f"+{c['df']/1e6:g} MHz" if c["df"] >= 1e6 else f"+{c['df']/1e3:g} kHz"
        lab += " (unlock)" if m["unlocked"] else ""
        ms = c["t"] * 1e3
        err = wrap(c["theta"] - m["theta_final"])
        ax[0, 0].plot(ms, err, color=col, lw=1.1, label=lab)
        ax[0, 1].plot(ms, np.abs(err) + 1e-3, color=col, lw=1.1, label=lab)
        ax[1, 0].plot(ms, c["R"] / m["R_final"], color=col, lw=1.1, label=lab)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.axvline(0, color="k", lw=0.8)
        a.axvspan(0, settle_s * 1e3, color="orange", alpha=0.08)
        a.set_xlim(-PRE_S * 1e3, 200)
        a.set_xlabel("Time after step command (ms)")
        a.grid(True, alpha=0.3)
    ax[0, 0].set_ylabel("Phase - final phase (deg)")
    ax[0, 0].set_ylim(-180, 180); ax[0, 0].set_yticks(range(-180, 181, 90))
    ax[0, 0].set_title("Phase step response (upward steps from 1.2 GHz)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_ylim(1e-2, 300)
    ax[0, 1].axhline(1, color="gray", ls="--", lw=0.8); ax[0, 1].axhline(0.2, color="gray", ls=":", lw=0.8)
    ax[0, 1].set_ylabel("|phase error| (deg, log)")
    ax[0, 1].set_title("Phase settling (dashed 1 deg, dotted 0.2 deg)")
    ax[1, 0].set_ylabel("R / final R")
    ax[1, 0].set_ylim(-0.05, 1.6)
    ax[1, 0].set_title("Amplitude step response  (shaded = current settle window)")

    dfs = np.array([c["df"] for c, _ in results])
    for key, mk, lab in (("t_phase_1deg", "o", "phase < 1 deg"), ("t_phase_0.2deg", "s", "phase < 0.2 deg (or 3x noise)"),
                         ("t_R_1pct", "^", "R < 1 %"), ("t_opc", "x", "generators report done (*OPC?)")):
        ax[1, 1].scatter(np.abs(dfs), [m[key] * 1e3 for _, m in results], marker=mk, label=lab)
    unl = np.array([m["unlocked"] for _, m in results])
    if unl.any():
        ax[1, 1].scatter(np.abs(dfs[unl]), [0.5] * unl.sum(), marker="|", s=300, color="red",
                         label="reference unlock seen")
    ax[1, 1].axhline(settle_s * 1e3, color="orange", ls="--", lw=1, label="current settle window")
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_xlabel("|frequency step| (Hz)"); ax[1, 1].set_ylabel("Time after step (ms)")
    ax[1, 1].set_title("Settling time vs step size (up and down steps)")
    ax[1, 1].legend(fontsize=8); ax[1, 1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(DATA_DIR, f"lockin_step_test{tag}.png")
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()
