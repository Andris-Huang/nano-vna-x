"""Analyze an amp_harmonics.py run: gain, P1dB, Psat, H2/H3 vs input power and frequency.

    python analysis_amp_harmonics.py data/11062026/amp/amp_harm_full_203342.npz

Output-referred levels add the nominal 20 dB pad back (no cable de-embedding); input = generator setting.
G0 = mean gain over the lowest 4 input powers. Input P1dB by linear interpolation of the gain drop.
Harmonic slopes (dB per dB of input) are fit over the lowest 6 input powers; small-signal
harmonic intercept points: OIPn = (n*P1 - Pn)/(n-1) at the lowest input power.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1]
d = np.load(path)
R, cols, freqs, powers = d["rows"], list(d["columns"]), d["freqs"], d["powers"]
c = {k: i for i, k in enumerate(cols)}
nF, nP = len(freqs), len(powers)
A = lambda k: R[:, c[k]].reshape(nF, nP)
PAD = 20.0
pin = A("pin_dBm")
h1o, h2o, h3o = A("h1_dBm") + PAD, A("h2_dBm") + PAD, A("h3_dBm") + PAD
gain = h1o - pin
G0 = gain[:, :4].mean(axis=1)
snr_min = {h: A(f"h{h}_snr_dB").min() for h in (1, 2, 3)}


def p1db(g, g0):
    drop = g0 - g
    k = np.flatnonzero(drop >= 1.0)
    if not len(k):
        return np.nan
    k = k[0]
    return powers[k - 1] + (1 - drop[k - 1]) * (powers[k] - powers[k - 1]) / (drop[k] - drop[k - 1])


P1in = np.array([p1db(gain[i], G0[i]) for i in range(nF)])
P1out = P1in + G0 - 1
s2 = np.array([np.polyfit(powers[:6], h2o[i, :6], 1)[0] for i in range(nF)])
s3 = np.array([np.polyfit(powers[:6], h3o[i, :6], 1)[0] for i in range(nF)])
OIP2 = 2 * h1o[:, 0] - h2o[:, 0]
OIP3 = (3 * h1o[:, 0] - h3o[:, 0]) / 2

print(f"min SNR over all points: H1 {snr_min[1]:.0f}  H2 {snr_min[2]:.0f}  H3 {snr_min[3]:.0f} dB")
print(" f GHz |  G0 dB | in P1dB | out P1dB | Pout@+3 | gain@+3 | H2 dBc @-10/+3 | H3 dBc @-10/+3 | slope H2,H3 | OIP2h OIP3h (dBm)")
for i, f in enumerate(freqs):
    print(f" {f/1e9:5.2f} | {G0[i]:6.2f} | {P1in[i]:+7.2f} | {P1out[i]:+8.2f} | {h1o[i,-1]:+7.2f} | {gain[i,-1]:7.2f} |"
          f" {h2o[i,0]-h1o[i,0]:+6.1f} / {h2o[i,-1]-h1o[i,-1]:+6.1f} | {h3o[i,0]-h1o[i,0]:+6.1f} / {h3o[i,-1]-h1o[i,-1]:+6.1f} |"
          f" {s2[i]:4.2f}, {s3[i]:4.2f} | {OIP2[i]:+6.1f} {OIP3[i]:+6.1f}")
# H3 non-monotonic? peak of H3 dBc vs input
for i, f in enumerate(freqs):
    dh = np.diff(h3o[i])
    if (dh < -0.5).any():
        print(f"  {f/1e9:.2f} GHz: H3 drops with rising input at Pin = {powers[1:][dh < -0.5]}")

base = path[:-4]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
cm = plt.get_cmap("viridis")
for i, f in enumerate(freqs):
    col = cm(i / (nF - 1))
    lab = f"{f/1e9:.2f} GHz"
    ax[0, 0].plot(powers, gain[i], color=col, label=lab)
    ax[0, 1].plot(powers, h1o[i], color=col)
    ax[0, 1].plot(powers, h2o[i], color=col, ls="--")
    ax[0, 1].plot(powers, h3o[i], color=col, ls=":")
    ax[1, 0].plot(powers, h2o[i] - h1o[i], color=col, ls="--")
    ax[1, 0].plot(powers, h3o[i] - h1o[i], color=col, ls=":")
ax[0, 0].set_ylabel("gain (dB)"); ax[0, 0].set_title("Gain vs input power"); ax[0, 0].legend(fontsize=7, ncol=2)
ax[0, 1].set_ylabel("output (dBm, amp output plane)"); ax[0, 1].set_title("H1 solid, H2 dashed, H3 dotted")
ax[1, 0].set_ylabel("dBc"); ax[1, 0].set_title("H2 (dashed) and H3 (dotted) relative to fundamental")
for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
    a.set_xlabel("P_in (dBm, generator)"); a.grid(alpha=.3)
a = ax[1, 1]
a.plot(freqs / 1e9, G0, "o-", label="G0 (dB)")
a.plot(freqs / 1e9, P1out, "s-", label="output P1dB (dBm)")
a.plot(freqs / 1e9, h1o[:, -1], "^-", label="Pout @ +3 dBm in (dBm)")
a.plot(freqs / 1e9, P1in, "v-", label="input P1dB (dBm)")
a.set_xlabel("f (GHz)"); a.set_title("vs frequency"); a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(base + "_analysis.png", dpi=110)
print("plot", base + "_analysis.png")
