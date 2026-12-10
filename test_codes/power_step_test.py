"""Is the RF-power inner loop of freq_power_sweep too fast for the lock-in?

Part 1 - step response. The SR830 internal buffer records R and theta at 512 Hz
while the setup makes exactly the transitions of the power-sweep inner loop,
through the real HeterodyneSetup methods (so t = 0 is the same _t_step the sweep
times its dead time from):
    +5 -> +8 -> +11 -> +14 dBm (power steps), and
    +14 dBm @ f -> +5 dBm @ f + 5 MHz (power reset + frequency step).
Settling times are compared with when the sweep takes its first reading
(>= min_step_wait_s, then relock check, then settle_s).

Part 2 - real code path. A short freq_power_sweep (11 frequencies x the power list)
is run twice with the default wait and once with a 0.5 s wait. If default vs slow
differs no more than default vs default (repeatability), the default wait is enough.

Settings come from configs/default.json (shared LO, LO+offset power, power list).
Lock-in buffer/display settings are saved and restored; RF is off at the end.
Results go to data/<date>/power_step_test.{png,json} (not into the run folder).

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe power_step_test.py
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
from lockin_step_test import SRATE_HZ, SRATE_IDX, settle_metrics, wrap
from s11_run import load_config, power_list

# set from the config in main(): two test frequencies inside start..stop and the sweep step
F_TEST = [1.2e9, 1.7e9]
F_STEP = 5e6
PRE_S, POST_S = 0.15, 1.50
SLOW_WAIT_S = 0.5


def capture(h, action):
    """Record the buffer around action(h); t = 0 at h._t_step as set by the action."""
    q, w = h._q, h.lockin.write
    w("REST"); q("LIAS?")
    w("STRT"); t_start = time.perf_counter()
    q("SPTS?")
    unlock_t, ovl = [], 0
    while time.perf_counter() - t_start < PRE_S:
        st = int(q("LIAS?")); ovl |= st & 0b111
        if st & 8:
            unlock_t.append(time.perf_counter() - t_start)
    action(h)
    t_done = time.perf_counter() - t_start
    t_step = h._t_step - t_start
    while time.perf_counter() - t_start < PRE_S + POST_S:
        st = int(q("LIAS?")); ovl |= st & 0b111
        if st & 8:
            unlock_t.append(time.perf_counter() - t_start)
    w("PAUS")
    n = int(q("SPTS?"))
    old_to = h.lockin.timeout
    h.lockin.timeout = 20000          # ASCII buffer transfer of ~800 points takes a few s over GPIB
    try:
        r = np.array([float(v) for v in q(f"TRCA? 1,0,{n}").strip(",").split(",")])
        th = np.array([float(v) for v in q(f"TRCA? 2,0,{n}").strip(",").split(",")])
    finally:
        h.lockin.timeout = old_to
    return {"t": np.arange(n) / SRATE_HZ - t_step, "R": r, "theta": th,
            "unlock_t": np.array(unlock_t) - t_step, "t_opc": t_done - t_step, "overload_bits": ovl}


def part1(h, powers, first_read_s):
    """Transitions of the power-outer sweep: the per-point frequency step (at the
    lowest and highest power) and the power steps between sweeps."""
    results = []
    for f0 in F_TEST:
        steps = []
        for pw in sorted({powers[0], powers[-1]}):
            def fstep(hh, pw=pw, f0=f0):
                hh.set_frequency(f0 + F_STEP)
            steps.append((f"+{F_STEP/1e6:g} MHz @ {pw:+g} dBm", fstep, pw, f0))
        for a, b in zip(powers[:-1], powers[1:]):
            steps.append((f"{a:+g}->{b:+g} dBm", lambda hh, p=b: hh.set_rf_power(p), a, f0))
        for name, act, p_start, f_start in steps:
            h.set_rf_power(p_start); h.set_frequency(f_start)
            time.sleep(1.0)                          # start from a settled state
            c = capture(h, act)
            m = settle_metrics(c)
            m.update(f_Hz=f0, step=name, overload_bits=c["overload_bits"],
                     t_settled=max(m["t_phase_0.2deg"], m["t_R_1pct"]),
                     margin_s=first_read_s - max(m["t_phase_0.2deg"], m["t_R_1pct"]))
            results.append((c, m))
            tol = max(0.2, 3 * m["phase_noise"])
            print(f"{f0/1e9:.2f} GHz {name:>24}: unlock {'YES' if m['unlocked'] else 'no '} | "
                  f"cmd done {m['t_opc']*1e3:5.1f} ms | phase<1deg {m['t_phase_1deg']*1e3:5.1f} ms, "
                  f"phase<{tol:.2f}deg {m['t_phase_0.2deg']*1e3:5.1f} ms, R<1% {m['t_R_1pct']*1e3:5.1f} ms "
                  f"| margin to first read {m['margin_s']*1e3:+6.1f} ms"
                  + (f" | OVERLOAD bits {c['overload_bits']}" if c["overload_bits"] else ""))
    return results


def part2(h, powers, n_avg, default_wait):
    def sweep():
        f, rows, _, _ = h.power_outer_sweep(F_TEST[0], F_TEST[0] + 10 * F_STEP, 11, powers, n_avg=n_avg,
                                            save=False, label="check", progress=False, autorange=None)
        return {p: np.array([r["X_V"] + 1j * r["Y_V"] for r in rows[p]]) for p in powers}, rows
    runs = {}
    for key, wait in (("default_a", default_wait), ("default_b", default_wait), ("slow", SLOW_WAIT_S)):
        h._step_wait_override = wait
        h.refresh_lockin_settings()
        print(f"\nsweep '{key}': min wait after step {h.min_step_wait_s*1e3:.0f} ms")
        runs[key] = sweep()
    h._step_wait_override = default_wait
    h.refresh_lockin_settings()
    out = {}
    for p in powers:
        za, zb, zs = runs["default_a"][0][p], runs["default_b"][0][p], runs["slow"][0][p]
        def stats(z1, z2):
            ok = np.isfinite(z1) & np.isfinite(z2)
            d_db = 20 * np.log10(np.abs(z1[ok]) / np.abs(z2[ok]))
            d_ph = np.degrees(np.angle(z1[ok] / z2[ok]))
            return dict(dB_mean=float(np.mean(d_db)), dB_max=float(np.max(np.abs(d_db))),
                        deg_mean=float(np.mean(d_ph)), deg_max=float(np.max(np.abs(d_ph))), n=int(ok.sum()))
        rep = stats(za, zb)
        fast = stats(0.5 * (za + zb), zs)
        out[p] = dict(repeat=rep, default_vs_slow=fast)
        print(f"RF {p:+5g} dBm: default vs default  |dB| max {rep['dB_max']:.3f}, |deg| max {rep['deg_max']:.2f}"
              f"   ||   default vs 0.5 s wait  mean {fast['dB_mean']:+.3f} dB / {fast['deg_mean']:+.2f} deg, "
              f"max {fast['dB_max']:.3f} dB / {fast['deg_max']:.2f} deg  ({fast['n']} pts)")
    return out, runs


def plot(results, first_read_s, settle_s, out_png):
    fig, ax = plt.subplots(len(F_TEST), 2, figsize=(14, 4.2 * len(F_TEST)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for row, f0 in enumerate(F_TEST):
        sub = [(c, m) for c, m in results if m["f_Hz"] == f0]
        for i, (c, m) in enumerate(sub):
            col = "tab:red" if i == 0 else cmap((i - 1) / max(1, len(sub) - 2))
            ms = c["t"] * 1e3
            ax[row, 0].plot(ms, np.abs(wrap(c["theta"] - m["theta_final"])) + 1e-3, color=col, lw=1.1, label=m["step"])
            ax[row, 1].plot(ms, c["R"] / m["R_final"], color=col, lw=1.1, label=m["step"])
        for a in ax[row]:
            a.axvline(0, color="k", lw=0.8)
            a.axvline(first_read_s * 1e3, color="tab:green", ls="--", lw=1.2, label="first sweep read (approx.)")
            a.axvspan(first_read_s * 1e3 - settle_s * 1e3, first_read_s * 1e3, color="tab:green", alpha=0.08)
            a.set_xlim(-PRE_S * 1e3, 1000); a.grid(True, alpha=0.3)
            a.set_xlabel("Time after step command (ms)")
        ax[row, 0].set_yscale("log"); ax[row, 0].set_ylim(1e-2, 300)
        ax[row, 0].axhline(1, color="gray", ls="--", lw=0.8); ax[row, 0].axhline(0.2, color="gray", ls=":", lw=0.8)
        ax[row, 0].set_ylabel("|phase - final| (deg)")
        ax[row, 0].set_title(f"{f0/1e9:g} GHz: phase settling")
        ax[row, 1].set_ylabel("R / final R"); ax[row, 1].set_ylim(0.0, 1.6)
        ax[row, 1].set_title(f"{f0/1e9:g} GHz: amplitude settling")
        ax[row, 1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print("saved", out_png)


def main():
    global F_TEST, F_STEP
    cfg_name = sys.argv[1] if len(sys.argv) > 1 else "default"
    c, cfg_path = load_config(cfg_name)
    c["power_sweep"] = True
    powers = power_list(c)
    F_STEP = (c["stop_hz"] - c["start_hz"]) / (c["points"] - 1)
    span = c["stop_hz"] - c["start_hz"]
    F_TEST = [c["start_hz"] + round(x * span / F_STEP) * F_STEP for x in (0.3, 0.7)]
    tag = os.path.splitext(os.path.basename(cfg_path))[0]
    print(f"test frequencies {[f/1e9 for f in F_TEST]} GHz, step {F_STEP/1e6:g} MHz, harmonic {c['harmonic']}")
    print(f"config {cfg_path}: powers {powers} dBm, LO+offset {c['lo_offset_power_dbm']:+g} dBm, "
          f"shared LO {c['shared_lo']}, n_avg {c['n_avg']}")
    with HeterodyneSetup(offset_hz=c["offset_hz"], lo_power_dbm=c["lo_power_dbm"],
                         lo_offset_power_dbm=c["lo_offset_power_dbm"], shared_lo=c["shared_lo"],
                         harmonic=int(c["harmonic"]), step_wait_s=c.get("step_wait_s")) as h:
        sens = c.get("lockin_sensitivity_V")
        h.set_lockin(tc_s=c.get("lockin_tc_s"), slope_db_oct=c.get("lockin_slope_db_oct"),
                     sensitivity_V=None if sens in (None, "auto") else sens)
        if sens == "auto":   # one range for the whole test, set at the highest power
            ar = h.autorange(F_TEST[0], F_TEST[-1] + F_STEP, max(powers), points=11,
                             headroom=float(c.get("autorange_headroom", 1.5)))
            print(f"auto-range: max R {ar['max_R_V']*1e3:.2f} mV -> {h.sensitivity_V*1e3:g} mV full scale")
        # sweep timing: dead time from _t_step, then (relock poll) + settle_s before the first read
        first_read_s = h.min_step_wait_s + h.settle_s
        print(f"lock-in TC {h.tc_s*1e3:g} ms, sens {h.sensitivity_V:g} V, settle_s {h.settle_s*1e3:.0f} ms, "
              f"min wait {h.min_step_wait_s*1e3:.0f} ms -> first sweep read >= {first_read_s*1e3:.0f} ms after the step")
        q, w = h._q, h.lockin.write
        saved = {k: q(k + "?") for k in ("SRAT", "SEND", "TSTR")}
        saved["DDEF 1"] = q("DDEF? 1"); saved["DDEF 2"] = q("DDEF? 2")
        try:
            w("DDEF 1,1,0"); w("DDEF 2,1,0")
            w(f"SRAT {SRATE_IDX}"); w("SEND 0"); w("TSTR 0")
            h.set_rf_power(powers[0]); h.set_frequency(F_TEST[0], verify=True)
            h.outputs(True)
            time.sleep(1.0)
            print("\n=== part 1: step response (SR830 buffer, 512 Hz) ===")
            results = part1(h, powers, first_read_s)
        finally:
            h.outputs(False)
            w(f"SRAT {saved['SRAT']}"); w(f"SEND {saved['SEND']}"); w(f"TSTR {saved['TSTR']}")
            w(f"DDEF 1,{saved['DDEF 1']}"); w(f"DDEF 2,{saved['DDEF 2']}")
            w("REST")
            print("lock-in settings restored, RF off")
        print(f"\n=== part 2: real power_outer_sweep, config wait {c.get('step_wait_s')} s vs {SLOW_WAIT_S} s ===")
        cmp, _ = part2(h, powers, c["n_avg"], c.get("step_wait_s"))
        timing = dict(tc_s=h.tc_s, settle_s=h.settle_s, min_step_wait_s=h.min_step_wait_s,
                      first_read_s=first_read_s, sensitivity_V=h.sensitivity_V)

    worst = max(results, key=lambda cm: cm[1]["t_settled"])[1]
    print(f"\nworst settling: {worst['step']} at {worst['f_Hz']/1e9:g} GHz: {worst['t_settled']*1e3:.0f} ms "
          f"vs first read at {first_read_s*1e3:.0f} ms (margin {worst['margin_s']*1e3:+.0f} ms)")
    os.makedirs(DATA_DIR, exist_ok=True)
    plot(results, first_read_s, timing["settle_s"], os.path.join(DATA_DIR, f"power_step_test_{tag}.png"))
    summary = dict(config=cfg_path, powers=powers, timing=timing,
                   steps=[{k: v for k, v in m.items()} for _, m in results],
                   sweep_comparison={str(p): v for p, v in cmp.items()})
    with open(os.path.join(DATA_DIR, f"power_step_test_{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print("saved", os.path.join(DATA_DIR, f"power_step_test_{tag}.json"))


if __name__ == "__main__":
    main()
