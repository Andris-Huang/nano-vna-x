"""Thru-calibrated fundamental (H1) of a bench_v2 DUT scan: DUT / thru, point by point (same f, same P_RF).

    G_cal  = G_dut - G_thru            (G = P(CH2_1) - P_det)  -> |S21| of the DUT in dB
    phi_cal = phi_dut - phi_thru        (phi = angle CH2_1 - angle CH1_1) -> angle S21 of the DUT
Path terms (mixer B, cables, detector arm, reference-arm AM-PM) cancel because the thru saw the same
P_RF / f grid. Also shows the thru itself and the thru's H2/H3 (setup-generated harmonics floor).

usage: python src/plotting/plot_bench_v2_thru_cal.py <dut.npz> <thru.npz>  ->  <dut stem>_H1_thrucal.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def unwrap_rows(ph_deg):
    ph = np.degrees(np.unwrap(np.radians(ph_deg), axis=1))
    return ph - 360 * np.round((ph[:, :1] - ph[:1, :1]) / 360)


def main(pdut, pthru):
    D, T = np.load(pdut), np.load(pthru)
    assert np.allclose(D["f_rf"], T["f_rf"]) and np.allclose(D["p_rf"], T["p_rf"]), "grids differ"
    f = D["f_rf"]; fg = f / 1e9; p = D["p_rf"]
    Gd, Gt = D["amp_db"][..., 0], T["amp_db"][..., 0]
    G = Gd - Gt
    ratio = (D["ch2"][..., 0] / D["ch1"][..., 0]) / (T["ch2"][..., 0] / T["ch1"][..., 0])
    ph = unwrap_rows(np.degrees(np.angle(ratio)))
    ph -= 360 * np.round(np.median(ph) / 360)
    k, b = np.polyfit(np.tile(f, len(p)), ph.ravel(), 1)
    tau = -k / 360
    resid = ph - (k * f + b)
    dG, dph = G - G[:1], ph - ph[:1]
    pdet = D["pdet"]

    cols = plt.cm.viridis(np.linspace(0, 0.95, len(p)))
    fig, axs = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    a = axs[0, 0]
    for i in range(len(p)):
        a.plot(fg, G[i], color=cols[i], label=f"{p[i]:.1f}")
    a.set(title="DUT |S21| at H1 (thru-calibrated)", xlabel="f_RF (GHz)", ylabel="dB")
    a.legend(title="P_RF (dBm)", fontsize=8, ncol=2)

    a = axs[0, 1]
    for i in range(len(p)):
        a.plot(fg, dG[i], color=cols[i])
    a.axhline(0, color="gray", lw=0.8)
    a.set(title=f"AM-AM: |S21| change vs P_RF = {p[0]:.0f} dBm", xlabel="f_RF (GHz)", ylabel="ΔG (dB)")
    ax2 = a.inset_axes([0.58, 0.62, 0.4, 0.35])
    ax2.plot(np.median(pdet, 1), np.median(dG, 1), "ko-", ms=3)
    ax2.set_xlabel("P_det (dBm)", fontsize=7); ax2.set_ylabel("median ΔG", fontsize=7)
    ax2.tick_params(labelsize=7); ax2.grid(alpha=0.3)

    a = axs[0, 2]
    for i in (0, len(p) - 1):
        a.plot(fg, Gd[i], color=cols[i], lw=1.5, label=f"DUT  {p[i]:.0f} dBm")
        a.plot(fg, Gt[i], color=cols[i], lw=1.5, ls="--", label=f"thru {p[i]:.0f} dBm")
    a.set(title="raw H1 gain: DUT vs thru", xlabel="f_RF (GHz)", ylabel="P(CH2) − P_det (dB)")
    a.legend(fontsize=8)

    a = axs[1, 0]
    for i in range(len(p)):
        a.plot(fg, ph[i], color=cols[i])
    a.plot(fg, k * f + b, "k--", lw=1, label=f"linear fit: τ = {tau*1e12:.0f} ps")
    a.set(title="DUT ∠S21 at H1 (thru-calibrated)", xlabel="f_RF (GHz)", ylabel="deg")
    a.legend(fontsize=8)

    a = axs[1, 1]
    for i in range(len(p)):
        a.plot(fg, dph[i], color=cols[i])
    a.axhline(0, color="gray", lw=0.8)
    a.set(title=f"AM-PM: ∠S21 change vs P_RF = {p[0]:.0f} dBm", xlabel="f_RF (GHz)", ylabel="Δφ (deg)")
    ax2 = a.inset_axes([0.58, 0.62, 0.4, 0.35])
    ax2.plot(np.median(pdet, 1), np.median(dph, 1), "ko-", ms=3)
    ax2.set_xlabel("P_det (dBm)", fontsize=7); ax2.set_ylabel("median Δφ", fontsize=7)
    ax2.tick_params(labelsize=7); ax2.grid(alpha=0.3)

    a = axs[1, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        for n, c in ((1, "C1"), (2, "C2")):
            for i, ls in ((0, ":"), (len(p) - 1, "-")):
                a.plot(fg, D["amp_db"][i, :, n], color=c, ls=ls, lw=1.3, label=f"DUT H{n+1} {p[i]:.0f} dBm")
                a.plot(fg, T["amp_db"][i, :, n], color="gray" if n == 1 else "k", ls=ls, lw=1.0,
                       label=f"thru H{n+1} {p[i]:.0f} dBm")
    a.set(title="H2/H3: DUT vs thru (setup floor)", xlabel="f_RF (GHz)", ylabel="P(CH2_n) − P_det (dB)")
    a.legend(fontsize=7, ncol=2)

    for a in axs.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(f"bench_v2 H1 thru-calibrated — {os.path.basename(pdut)} / {os.path.basename(pthru)}",
                 fontsize=13, weight="bold")
    out = os.path.splitext(pdut)[0] + "_H1_thrucal.png"
    fig.savefig(out, dpi=110)
    print("saved", out)
    print(f"residual delay vs thru tau = {tau*1e12:.1f} ps")
    print("|S21| median per row:", np.round(np.median(G, 1), 2))
    print("|S21| ripple p-p per row:", np.round(np.ptp(G, 1), 2))
    print("dG median per row:", np.round(np.median(dG, 1), 3))
    print("dphi median per row:", np.round(np.median(dph, 1), 2))
    print("phase resid rms per row:", np.round(np.std(resid, 1), 2))
    print("thru dphi (raw AM-PM of setup) median per row:",
          np.round(np.median(unwrap_rows(T["phase_deg"][..., 0]) - unwrap_rows(T["phase_deg"][..., 0])[:1], 1), 2))
    print("thru dG median per row:", np.round(np.median(Gt - Gt[:1], 1), 3))
    for n in (1, 2):
        print(f"H{n+1} median per row  DUT:", np.round(np.nanmedian(D['amp_db'][..., n], 1), 1),
              " thru:", np.round(np.nanmedian(T['amp_db'][..., n], 1), 1))
    np.savez(os.path.splitext(pdut)[0] + "_H1_thrucal.npz", f_rf=f, p_rf=p, s21=10 ** (G / 20) * np.exp(1j * np.radians(ph)),
             G_db=G, phase_deg=ph, tau_s=tau)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
