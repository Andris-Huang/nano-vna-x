"""HD2 of the DUT from the lock-in runs (11/06 run1), laid out like analysis_amp_harmonics.py,
with the spectrum-analyser amplifier run (amp_harm_full_203342, same DUT) overlaid.

    python analysis_hd2.py [--run run2] [--pre-pad 0] [--line-loss 0]

Inputs: fundamental  s21_dut     (DUT on, 21:53, harmonic 1)
        2nd harmonic s21_dut_h2  (DUT on, 21:24, harmonic 2)
P_in = RF setting - line_loss - pre_pad. Default line_loss 0 (user, 11/06: no 5.5 dB correction; the
11/04 value does not apply to the 4-way-splitter wiring), so P_in = RF setting.

HD2_raw = H2 (lock-in dBm) - H1 (lock-in dBm), per frequency and power, where both locked.
It is UNCALIBRATED: the receiver's conversion at 2f (LO+offset at 2f+25k) and at f
(LO+offset at f+25k) differ by an unknown amount, so HD2_raw has an unknown constant
offset per frequency vs the true dBc. Its change with power is meaningful, except where
the receiver compresses (H1 IF above about -21 dBV, 11/04 mixer curve), which pushes HD2_raw up.
Shared-LO caveat: the split RF is also the receiver LO, so LO drive changes with power.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN = os.path.join(HERE, "data", "11062026", "run1")   # replaced by --run
SA = os.path.join(HERE, "data", "11062026", "amp", "amp_harm_full_203342.npz")
DBV_TO_DBM = 13.0103
SA_PAD = 20.0
COMPRESS_DBV = -21.0          # receiver mildly compressed above this IF (11/04)
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # ordinal blue, low -> high power


def load(label):
    d = load_powers(RUN, label)
    p = np.array(list(d))
    f = np.array([r["freq_Hz"] for r in d[p[-1]][1]])
    z = np.array([[r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows]
                  for _, rows in d.values()])
    return p, f, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-pad", type=float, default=0.0)
    ap.add_argument("--line-loss", type=float, default=0.0, help="dB subtracted from the RF setting (default 0: P_in = RF setting)")
    ap.add_argument("--run", default="run1", help="run folder under data/11062026 (run1: 20 dB pad, run2: 30 dB)")
    ap.add_argument("--compress-dbv", type=float, default=COMPRESS_DBV)
    a = ap.parse_args()
    global RUN
    RUN = os.path.join(HERE, "data", "11062026", a.run)
    off = a.line_loss + a.pre_pad

    p1, f, z1 = load("s21_dut")
    p2, f2, z2 = load("s21_dut_h2")
    assert np.array_equal(p1, p2) and np.allclose(f, f2), "power/frequency grids differ"
    pin = p1 - off
    h1 = 20 * np.log10(np.abs(z1)) + DBV_TO_DBM          # dBm at the lock-in
    h2 = 20 * np.log10(np.abs(z2)) + DBV_TO_DBM
    hd2 = h2 - h1
    comp = (h1 - DBV_TO_DBM) > a.compress_dbv
    g1 = h1 - pin[:, None]                                # raw fundamental S21

    d = np.load(SA)
    c = {k: i for i, k in enumerate(d["columns"])}
    fs, ps = d["freqs"], d["powers"]
    A = lambda k: d["rows"][:, c[k]].reshape(len(fs), len(ps))
    sa_h1, sa_h2 = A("h1_dBm") + SA_PAD, A("h2_dBm") + SA_PAD
    sa_g, sa_hd2 = sa_h1 - ps, sa_h2 - sa_h1

    idx = [int(np.argmin(abs(f - x))) for x in fs]
    j_ref = int(np.argmin(abs(ps - pin[0])))
    cm = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 10))
    for k, i in enumerate(idx):
        col = cm(k / (len(fs) - 1))
        ax[0, 0].plot(ps, sa_g[k] - sa_g[k, j_ref], "--", color=col, lw=1.2)
        ax[0, 0].plot(pin, g1[:, i] - g1[0, i], "o-", color=col, ms=5, label=f"{fs[k]/1e9:.2f} GHz")
        ax[0, 1].plot(pin, h1[:, i], "o-", color=col, ms=5)
        ax[0, 1].plot(pin, h2[:, i], "s--", color=col, ms=5)
        ax[1, 0].plot(ps, sa_hd2[k], "--", color=col, lw=1.2)
        ax[1, 0].plot(pin, hd2[:, i], "o-", color=col, ms=5)
        cc = comp[:, i] & np.isfinite(hd2[:, i])
        ax[1, 0].plot(pin[cc], hd2[cc, i], "o", ms=10, mfc="none", mec="#c92a2a", mew=1.2)
    xl = ("P_in (dBm; lock-in = RF setting, SA = generator setting)" if off == 0 else f"P_in (dBm; lock-in = RF setting − {off:g} dB, SA = generator setting)")
    ax[0, 0].set_title(f"Gain change vs input (relative to P_in {pin[0]:+g} dBm)\nlock-in fundamental solid, SA dashed")
    ax[0, 0].set_ylabel("Δ gain (dB)")
    ax[0, 0].legend(fontsize=7, ncol=2, loc="lower left")
    ax[0, 1].set_title("Lock-in level: H1 solid (circles), H2 dashed (squares)")
    ax[0, 1].set_ylabel("lock-in R (dBm, 50 Ω) — uncalibrated")
    ax[0, 1].axhline(COMPRESS_DBV + DBV_TO_DBM, color="#c92a2a", lw=0.8, ls=":")
    ax[0, 1].text(pin[0], COMPRESS_DBV + DBV_TO_DBM + 0.6, "receiver compression starts (11/04)", fontsize=7, color="#c92a2a")
    ax[1, 0].set_title("HD2 = H2 − H1: lock-in raw solid, SA dashed (dBc)\nred ring: fundamental IF in receiver compression")
    ax[1, 0].set_ylabel("dB (lock-in uncalibrated offset) / dBc (SA)")
    for x in (ax[0, 0], ax[0, 1], ax[1, 0]):
        x.set_xlabel(xl); x.grid(alpha=.3)

    a4 = ax[1, 1]
    for n, p in enumerate(p1):
        a4.plot(f / 1e9, hd2[n], "-", color=RAMP[n], lw=1.4, label=f"lock-in RF {p:+g} dBm (P_in {pin[n]:+g})")
    for n, p in enumerate(pin):
        j = np.flatnonzero(np.isclose(ps, p))
        if len(j):
            a4.plot(fs / 1e9, sa_hd2[:, j[0]], "s", color=RAMP[n], ms=7, mec="white", mew=1.2)
    a4.plot([], [], "s", color="0.4", mec="white", label="SA at the same P_in (squares)")
    a4.set_title("HD2 vs frequency, per input power")
    a4.set_xlabel("f (GHz, fundamental)"); a4.set_ylabel("dB")
    a4.grid(alpha=.3); a4.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"DUT HD2 — lock-in scheme (11/06 {a.run}: s21_dut + s21_dut_h2, DUT on) vs SA amplifier run", fontsize=11)
    fig.tight_layout()
    png = os.path.join(RUN, "hd2_analysis.png")
    fig.savefig(png, dpi=110)

    print(f"P_in = {', '.join(f'{x:+g}' for x in pin)} dBm")
    print(" f GHz | lock-in HD2 raw per P_in (dB)             | SA HD2 dBc at same P_in      | dGain LI top vs low | SA")
    for k, i in enumerate(idx):
        sa = [sa_hd2[k, np.flatnonzero(np.isclose(ps, p))[0]] if np.isclose(ps, p).any() else np.nan for p in pin]
        jt = np.flatnonzero(np.isclose(ps, ps.max()))[0]
        print(f" {fs[k]/1e9:5.2f} | " + " ".join(f"{v:7.1f}" for v in hd2[:, i]) + " | "
              + " ".join(f"{v:6.1f}" for v in sa) + f" | {g1[-1, i]-g1[0, i]:+6.2f} | {sa_g[k, jt]-sa_g[k, j_ref]:+6.2f} (to +3)")
    for n, p in enumerate(pin):
        print(f"P_in {p:+5g}: median HD2 raw {np.nanmedian(hd2[n]):6.1f} dB over 1-2 GHz "
              f"({np.isfinite(hd2[n]).sum()} pts), {np.nanmedian(hd2[n][f <= 1.5e9]):6.1f} over 1-1.5; "
              f"{int(comp[n].sum())} pts with H1 in compression")
    print("plot", png)


if __name__ == "__main__":
    main()
