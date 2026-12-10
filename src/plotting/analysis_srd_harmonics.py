"""Plots for a srd_harmonics.py run: H1/H2/H3 vs frequency (one line per source power),
heat maps vs (power, frequency), and H2/H3 in dBc.

Usage: python src/plotting/analysis_srd_harmonics.py <run.npz>
Writes <run>_vs_freq.png, <run>_maps.png, <run>_dbc.png next to the npz.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(path):
    z = np.load(path)
    P, F, H, FL = z["P"], z["F"] / 1e9, z["H"], z["floor"]
    base = path[:-4]
    names = ["H1 (f)", "H2 (2f)", "H3 (3f)"]
    cm = plt.cm.viridis(np.linspace(0, 1, len(P)))

    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharex=True)
    for n in range(3):
        for i, p in enumerate(P):
            ax[n].plot(F, H[i, :, n], color=cm[i], lw=1, label=f"{p:+.2f} dBm")
        ax[n].set_title(names[n]); ax[n].set_xlabel("source frequency f (GHz)"); ax[n].grid(alpha=.3)
    ax[0].set_ylabel("power at SA input (dBm)")
    ax[2].legend(title="source power", fontsize=7, loc="best")
    fig.suptitle("SRD chain harmonics vs frequency (N5181A -> LNA -> BFCN-2435+ -> SRD -> FieldFox SA)")
    fig.tight_layout(); fig.savefig(base + "_vs_freq.png", dpi=120); plt.close(fig)

    if len(P) > 1:
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        for n in range(3):
            im = ax[n].pcolormesh(F, P, H[:, :, n], shading="nearest", cmap="viridis")
            fig.colorbar(im, ax=ax[n], label="dBm")
            ax[n].set_title(names[n]); ax[n].set_xlabel("source frequency f (GHz)")
        ax[0].set_ylabel("source power (dBm)")
        fig.tight_layout(); fig.savefig(base + "_maps.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for i, p in enumerate(P):
        ax[0].plot(F, H[i, :, 1] - H[i, :, 0], color=cm[i], lw=1, label=f"{p:+.2f} dBm")
        ax[1].plot(F, H[i, :, 2] - H[i, :, 0], color=cm[i], lw=1)
    for k, t in enumerate(["H2 (dBc)", "H3 (dBc)"]):
        ax[k].set_title(t); ax[k].set_xlabel("source frequency f (GHz)"); ax[k].grid(alpha=.3)
    ax[0].legend(title="source power", fontsize=7)
    for n, mk in zip(range(3), "o^s"):
        ax[2].plot(P, H[:, :, n].mean(1), mk + "-", label=names[n])
        ax[2].fill_between(P, H[:, :, n].min(1), H[:, :, n].max(1), alpha=.15)
    ax[2].set_title("band mean (shaded = min..max over f)"); ax[2].set_xlabel("source power (dBm)")
    ax[2].set_ylabel("dBm"); ax[2].grid(alpha=.3); ax[2].legend()
    fig.tight_layout(); fig.savefig(base + "_dbc.png", dpi=120); plt.close(fig)

    print(f"floor (zoom median) min margin: H1 {np.nanmin(H[:,:,0]-FL[:,:,0]):.1f} dB, "
          f"H2 {np.nanmin(H[:,:,1]-FL[:,:,1]):.1f} dB, H3 {np.nanmin(H[:,:,2]-FL[:,:,2]):.1f} dB above floor")
    for i, p in enumerate(P):
        print(f"P {p:+.2f}: H1 {H[i,:,0].min():+.1f}..{H[i,:,0].max():+.1f}  H2 {H[i,:,1].min():+.1f}..{H[i,:,1].max():+.1f}"
              f"  H3 {H[i,:,2].min():+.1f}..{H[i,:,2].max():+.1f} dBm")
    print("saved", base + "_vs_freq.png", base + "_maps.png" if len(P) > 1 else "", base + "_dbc.png")


if __name__ == "__main__":
    main(sys.argv[1])
