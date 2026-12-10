"""Raw readings of a bench_v2 scan (no referencing to the detector, no CH2/CH1 ratio).

Rows: CH1 tone power (dBm into 50 ohm), CH2 tone power, CH1 phase, CH2 phase (deg, cosine phase at the
scope trigger), and detector/IF diagnostics (V_det, P_det from the ZX47-40 fit, f_IF - offset).
Columns: harmonics H1..H3 (IF = n * offset).

usage: python src/plotting/plot_bench_v2_raw.py data/12082026/bench_v2/dut_pf_211454.npz
Output: <npz stem>_raw.png next to the data.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def dbm(c, r=50.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(np.abs(c) ** 2 / 2 / r) + 30


def main(path):
    d = np.load(path)
    f = d["f_rf"] / 1e9
    p = d["p_rf"]
    nh = d["ch1"].shape[2]
    offset = np.nanmedian(d["f_if"])

    fig, axs = plt.subplots(5, nh, figsize=(5.2 * nh, 17), sharex=True, sharey=True, constrained_layout=True)

    def show(ax, z, title, cmap, unit, vmin=None, vmax=None):
        if vmin is None:
            vmin, vmax = np.nanpercentile(z, [1, 99])
        m = ax.pcolormesh(f, p, z, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
        fig.colorbar(m, ax=ax, label=unit, pad=0.01)
        ax.set_title(title, fontsize=10)

    for k in range(nh):
        n = int(d["n"][k])
        show(axs[0, k], dbm(d["ch1"][..., k]), f"CH1 (phase ref)  H{n} @ {n*offset/1e6:.0f} MHz", "viridis", "dBm")
        show(axs[1, k], dbm(d["ch2"][..., k]), f"CH2 (DUT)  H{n}", "viridis", "dBm")
        show(axs[2, k], np.degrees(np.angle(d["ch1"][..., k])), f"CH1 phase  H{n}", "twilight", "deg", -180, 180)
        show(axs[3, k], np.degrees(np.angle(d["ch2"][..., k])), f"CH2 phase  H{n}", "twilight", "deg", -180, 180)

    show(axs[4, 0], d["vdet"], "CH3 detector voltage V_det", "magma", "V")
    show(axs[4, 1], d["pdet"], "P_det (ZX47-40 fit)", "magma", "dBm")
    show(axs[4, 2], (d["f_if"] - 20e6) / 1e3, "fitted f_IF − 20 MHz", "coolwarm", "kHz")
    for ax in axs[-1]:
        ax.set_xlabel("f_RF (GHz)")
    for ax in axs[:, 0]:
        ax.set_ylabel("P_RF (dBm)")
    fig.suptitle(f"bench_v2 raw readings — {os.path.basename(path)}", fontsize=13, weight="bold")
    out = os.path.splitext(path)[0] + "_raw.png"
    fig.savefig(out, dpi=110)
    print("saved", out)


def plot_detector(path):
    """CH3 power detector: V_det and P_det vs f per power row, P_det vs P_RF, and P_RF - P_det."""
    d = np.load(path)
    f, p, v, pd = d["f_rf"] / 1e9, d["p_rf"], d["vdet"], d["pdet"]
    cols = plt.cm.viridis(np.linspace(0, 0.95, len(p)))
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    for i in range(len(p)):
        axs[0, 0].plot(f, v[i], color=cols[i], label=f"{p[i]:.1f} dBm")
        axs[0, 1].plot(f, pd[i], color=cols[i])
        axs[1, 1].plot(f, p[i] - pd[i], color=cols[i])
    axs[0, 0].set(title="Detector output V_det (CH3, mean of record)", ylabel="V")
    axs[0, 0].legend(title="P_RF", fontsize=8, ncol=2)
    axs[0, 1].set(title="P_det = A(f) − 40·V_det  (ZX47-40 fit)", ylabel="dBm")
    axs[1, 1].set(title="P_RF − P_det  (splitters + cables + detector cal)", ylabel="dB")
    for ax in (axs[0, 0], axs[0, 1], axs[1, 1]):
        ax.set_xlabel("f_RF (GHz)"); ax.grid(alpha=0.3)

    ax = axs[1, 0]
    fsel = [0, len(f) // 4, len(f) // 2, 3 * len(f) // 4, len(f) - 1]
    for j in fsel:
        ax.plot(p, pd[:, j], "o-", ms=4, label=f"{f[j]:.3f} GHz")
    slope, icpt = np.polyfit(np.repeat(p, len(f)), pd.ravel(), 1)
    ax.plot(p, slope * p + icpt, "k--", lw=1, label=f"fit all: slope {slope:.3f} dB/dB")
    ax.set(title="P_det vs P_RF", xlabel="P_RF (dBm)", ylabel="P_det (dBm)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f"bench_v2 power detector (ZX47-40-S+ on CH3) — {os.path.basename(path)}", fontsize=13, weight="bold")
    out = os.path.splitext(path)[0] + "_det.png"
    fig.savefig(out, dpi=110)
    print("saved", out, f"slope={slope:.3f} intercept={icpt:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
    plot_detector(sys.argv[1])
