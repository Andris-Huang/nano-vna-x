"""Lock-in harmonic-2 S21 run (11/06 run1) laid out like analysis_amp_harmonics.py, with the
spectrum-analyser amplifier run (amp_harm_full_203342, same DUT) overlaid where both exist.

    python analysis_s21_h2_vs_sa.py [--pre-pad 0] [--line-loss 0]

Input power at the DUT: P_in = P_RF - line_loss - pre_pad (11/04 calibration: line loss
5.5 dB for the split .12 path; pre_pad = 10 if the 10 dB pad is still in front of the DUT).
The lock-in measures only the 2f output and has no absolute calibration at 2f, so:
  * raw S21_2f = lock-in R (dBm, 50 ohm) - P_in   (includes the receiver's 2f conversion)
  * scheme comparison: each scheme's H2 is normalised to its own value at P_NORM
  * phase = conj(X+jY), relative to the top RF power
Shared-LO caveat: the split RF also drives the receiver LO, so the lock-in curves include
any change of the receiver's harmonic conversion with LO drive.

Frequencies: the SA grid (1.0-1.5 GHz, 50 MHz), viridis as in the amplifier plot.
Bottom right: H2 growth (dB per dB of input) over the common input range, vs frequency,
lock-in over the full 1-2 GHz (5 MHz points) and SA at its 50 MHz points.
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
RUN = os.path.join(HERE, "data", "11062026", "run1")
SA = os.path.join(HERE, "data", "11062026", "amp", "amp_harm_full_203342.npz")
DBV_TO_DBM = 13.0103
SA_PAD = 20.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-pad", type=float, default=0.0, help="attenuation between the line and the DUT (dB)")
    ap.add_argument("--line-loss", type=float, default=0.0, help="dB subtracted from the RF setting (default 0: P_in = RF setting)")
    ap.add_argument("--label", default="s21_dut_h2")
    a = ap.parse_args()
    off = a.line_loss + a.pre_pad

    # --- lock-in ---
    data = load_powers(RUN, a.label)
    prf = np.array(list(data))
    pin_li = prf - off
    f = np.array([r["freq_Hz"] for r in data[prf[-1]][1]])
    Z = np.array([[r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows]
                  for _, rows in data.values()])                      # [power, freq], conj
    h2_li = 20 * np.log10(np.abs(Z)) + DBV_TO_DBM                     # dBm at the lock-in
    s21 = h2_li - pin_li[:, None]
    dph = np.degrees(np.angle(Z / Z[-1]))

    # --- spectrum analyser (amplifier run) ---
    d = np.load(SA)
    cols = {k: i for i, k in enumerate(d["columns"])}
    fs, ps = d["freqs"], d["powers"]
    h2_sa = d["rows"][:, cols["h2_dBm"]].reshape(len(fs), len(ps)) + SA_PAD   # amp output plane

    # common normalisation point and slope range (inputs present in both grids)
    p_norm = min(pin_li, key=lambda p: abs(p - (-1.5)))
    i_norm = int(np.argmin(abs(pin_li - p_norm)))
    lo_rng = (max(pin_li.min(), ps.min()), min(pin_li.max(), ps.max()))
    li_sel = (pin_li >= lo_rng[0] - 1e-9) & (pin_li <= lo_rng[1] + 1e-9)
    if li_sel.sum() < 3:          # little overlap (P_in = RF setting): each scheme over its own range
        li_sel = np.ones(len(pin_li), bool)
        sa_sel = ps >= ps.max() - 3 - 1e-9
    else:
        sa_sel = (ps >= pin_li[li_sel].min() - 1e-9) & (ps <= pin_li[li_sel].max() + 1e-9)

    idx = [int(np.argmin(abs(f - x))) for x in fs]
    cm = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    for k, (i, fx) in enumerate(zip(idx, fs)):
        col = cm(k / (len(fs) - 1))
        lab = f"{fx/1e9:.2f} GHz"
        ax[0, 0].plot(pin_li, s21[:, i], "o-", color=col, ms=5, label=lab)
        n_li = h2_li[:, i] - h2_li[i_norm, i]
        j = int(np.argmin(abs(ps - p_norm)))
        n_sa = h2_sa[k] - h2_sa[k, j]
        ax[0, 1].plot(ps, n_sa, "--", color=col, lw=1.3)
        ax[0, 1].plot(pin_li, n_li, "o-", color=col, ms=5)
        ax[1, 0].plot(pin_li, dph[:, i], "o-", color=col, ms=5)
    ax[0, 0].set_title("Raw S21$_{2f}$ vs input power (lock-in; uncalibrated)")
    ax[0, 0].set_ylabel("lock-in H2 (dBm) − P_in (dB)")
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 1].set_title(f"H2 vs input, normalised at P_in {p_norm:+g} dBm\nlock-in solid + markers, SA amplifier run dashed")
    ax[0, 1].set_ylabel("H2 change (dB)")
    ax[0, 1].axvline(p_norm, color="0.6", lw=0.8)
    ax[0, 1].plot([], [], "o-", color="0.3", label="lock-in (11/06 run1)")
    ax[0, 1].plot([], [], "--", color="0.3", label="SA (amp_harm_full_203342)")
    ax[0, 1].legend(fontsize=8, loc="upper left")
    ax[1, 0].set_title(f"H2 phase vs input power, relative to RF {prf[-1]:+g} dBm (lock-in)")
    ax[1, 0].set_ylabel("Δ phase (deg)")
    ax[1, 0].axhline(0, color="0.5", lw=0.8)
    for x in (ax[0, 0], ax[0, 1], ax[1, 0]):
        x.set_xlabel("P_in (dBm; lock-in = RF setting, SA = generator setting)" if off == 0 else f"P_in (dBm; lock-in = RF setting − {off:g} dB, SA = generator setting)")
        x.grid(alpha=.3)

    # slopes vs frequency over the common input range
    x = pin_li[li_sel]
    def fit(y, xx):
        m = np.isfinite(y)
        return np.polyfit(xx[m], y[m], 1)[0] if m.sum() >= 3 else np.nan
    sl_li = np.array([fit(h2_li[li_sel, i], x) for i in range(len(f))])
    sl_sa = np.array([fit(h2_sa[k, sa_sel], ps[sa_sel]) for k in range(len(fs))])
    a4 = ax[1, 1]
    a4.plot(f / 1e9, sl_li, ".-", color="#2a78d6", ms=3, lw=1, label=f"lock-in, P_in {pin_li[li_sel].min():+g}…{pin_li[li_sel].max():+g} (≥3 locked powers)")
    a4.plot(fs / 1e9, sl_sa, "s", color="#e8590c", ms=6, label=f"SA amplifier run, P_in {ps[sa_sel].min():+g}…{ps[sa_sel].max():+g}")
    a4.axhline(2, color="0.4", ls=":", lw=1); a4.text(1.92, 2.05, "2 dB/dB", fontsize=8, color="0.4")
    a4.axhline(1, color="0.4", ls=":", lw=1); a4.text(1.92, 1.05, "1 dB/dB", fontsize=8, color="0.4")
    a4.set_title("H2 growth with input power, vs frequency")
    a4.set_ylabel("slope (dB per dB of input)"); a4.set_xlabel("f (GHz, fundamental)")
    a4.grid(alpha=.3); a4.legend(fontsize=8)
    fig.suptitle(f"DUT 2nd harmonic — lock-in scheme (11/06 run1, shared LO, LO+offset 2f+25 kHz) vs SA"
                 f"{'' if a.pre_pad == 0 else f'  [pre-DUT pad {a.pre_pad:g} dB]'}", fontsize=11)
    fig.tight_layout()
    png = os.path.join(RUN, "s21_h2_vs_sa_analysis.png")
    fig.savefig(png, dpi=110)

    print(f"P_in = P_RF - {off:g} dB -> {', '.join(f'{p:+g}' for p in pin_li)} dBm; normalised at {p_norm:+g}; "
          f"slopes over {x.min():+g}..{x.max():+g} dBm")
    print(" f GHz | raw S21_2f per P_in (dB)                    | slope LI  SA | dphase lowest vs top")
    for k, (i, fx) in enumerate(zip(idx, fs)):
        print(f" {fx/1e9:5.2f} | " + " ".join(f"{v:7.1f}" for v in s21[:, i])
              + f" | {sl_li[i]:5.2f} {sl_sa[k]:5.2f} | {dph[0, i]:+7.1f}")
    print(f"median slope: lock-in {np.nanmedian(sl_li):.2f} (1-2 GHz), {np.nanmedian(sl_li[f <= 1.5e9]):.2f} (1-1.5 GHz); "
          f"SA {np.nanmedian(sl_sa):.2f}")
    print("plot", png)


if __name__ == "__main__":
    main()
