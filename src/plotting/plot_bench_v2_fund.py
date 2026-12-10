"""Fundamental (H1) of a bench_v2 scan shown as line plots instead of colour maps.

Top row (amplitude):   G = P(CH2_1) - P_det vs f (one line per P_RF);  gain change vs P_det relative to the
                       lowest-power row (AM-AM / compression);  P_out (CH2_1, dBm) vs P_in (P_det).
Bottom row (phase):    unwrapped phi = angle(CH2_1) - angle(CH1_1) vs f;  residual after removing the best-fit
                       linear delay;  phase change vs P_det relative to the lowest-power row (AM-PM).
All quantities are raw (no thru cal): G includes mixer B conversion loss, cables and the detector arm.

usage: python src/plotting/plot_bench_v2_fund.py data/12082026/bench_v2/dut_pf_211454.npz  ->  <stem>_H1.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(path):
    d = np.load(path)
    f = d["f_rf"]; fg = f / 1e9; p = d["p_rf"]; pdet = d["pdet"]
    G = d["amp_db"][..., 0]
    with np.errstate(divide="ignore"):
        pout = 10 * np.log10(np.abs(d["ch2"][..., 0]) ** 2 / 100) + 30
    ph = np.degrees(np.unwrap(np.radians(d["phase_deg"][..., 0]), axis=1))
    # put every row on the same 360-degree branch as the lowest-power row at f[0]
    ph -= 360 * np.round((ph[:, :1] - ph[:1, :1]) / 360)

    # linear delay fit over all rows (phase = phi0 - 360 f tau)
    k, b = np.polyfit(np.tile(f, len(p)), ph.ravel(), 1)
    tau = -k / 360
    resid = ph - (k * f + b)
    dG = G - G[:1]
    dph = ph - ph[:1]

    cols = plt.cm.viridis(np.linspace(0, 0.95, len(p)))
    fsel = [0, 25, 50, 75, 100] if len(f) == 101 else list(np.linspace(0, len(f) - 1, 5).astype(int))
    fcol = plt.cm.tab10(np.arange(len(fsel)))

    fig, axs = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    a = axs[0, 0]
    for i in range(len(p)):
        a.plot(fg, G[i], color=cols[i], label=f"{p[i]:.1f}")
    a.set(title="H1 gain  G = P(CH2) − P_det", xlabel="f_RF (GHz)", ylabel="dB")
    a.legend(title="P_RF (dBm)", fontsize=8, ncol=2)

    a = axs[0, 1]
    for j, c in zip(fsel, fcol):
        a.plot(pdet[:, j], dG[:, j], "o-", ms=4, color=c, label=f"{fg[j]:.3f} GHz")
    a.plot(np.median(pdet, 1), np.median(dG, 1), "k-", lw=2.5, label="median over f")
    a.axhline(0, color="gray", lw=0.8)
    a.set(title="AM-AM: gain change vs input (ref. P_RF = %.0f dBm)" % p[0], xlabel="P_det (dBm)", ylabel="ΔG (dB)")
    a.legend(fontsize=8)

    a = axs[0, 2]
    for j, c in zip(fsel, fcol):
        a.plot(pdet[:, j], pout[:, j], "o-", ms=4, color=c, label=f"{fg[j]:.3f} GHz")
    x = np.array([pdet.min(), pdet.max()])
    j0 = fsel[2]
    a.plot(x, x + (pout[0, j0] - pdet[0, j0]), "k--", lw=1, label="1 dB/dB from lowest point")
    a.set(title="H1 output (CH2 IF) vs input", xlabel="P_det (dBm)", ylabel="P(CH2 H1) (dBm)")
    a.legend(fontsize=8)

    a = axs[1, 0]
    for i in range(len(p)):
        a.plot(fg, ph[i], color=cols[i])
    a.plot(fg, k * f + b, "k--", lw=1, label=f"linear fit: τ = {tau*1e9:.2f} ns")
    a.set(title="H1 phase  ∠CH2 − ∠CH1 (unwrapped)", xlabel="f_RF (GHz)", ylabel="deg")
    a.legend(fontsize=8)

    a = axs[1, 1]
    for i in range(len(p)):
        a.plot(fg, resid[i], color=cols[i])
    a.set(title=f"H1 phase minus {tau*1e9:.2f} ns delay", xlabel="f_RF (GHz)", ylabel="deg")

    a = axs[1, 2]
    for j, c in zip(fsel, fcol):
        a.plot(pdet[:, j], dph[:, j], "o-", ms=4, color=c, label=f"{fg[j]:.3f} GHz")
    a.plot(np.median(pdet, 1), np.median(dph, 1), "k-", lw=2.5, label="median over f")
    a.axhline(0, color="gray", lw=0.8)
    a.set(title="AM-PM: phase change vs input (ref. P_RF = %.0f dBm)" % p[0], xlabel="P_det (dBm)", ylabel="Δφ (deg)")
    a.legend(fontsize=8)

    for a in axs.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(f"bench_v2 fundamental (H1, 20 MHz IF) — {os.path.basename(path)}   [raw, no thru cal]",
                 fontsize=13, weight="bold")
    out = os.path.splitext(path)[0] + "_H1.png"
    fig.savefig(out, dpi=110)

    print("saved", out)
    print(f"delay tau = {tau*1e9:.3f} ns")
    print("G median per row:", np.round(np.median(G, 1), 2))
    print("dG median per row:", np.round(np.median(dG, 1), 2))
    print("dphi median per row:", np.round(np.median(dph, 1), 2))
    print("G ripple (max-min over f) per row:", np.round(np.ptp(G, 1), 2))
    print("phase residual rms per row:", np.round(np.std(resid, 1), 2), " p-p:", np.round(np.ptp(resid, 1), 1))
    print("min SNR1/SNR2 H1:", np.nanmin(d["snr1"][..., 0]).round(1), np.nanmin(d["snr2"][..., 0]).round(1))


if __name__ == "__main__":
    main(sys.argv[1])
