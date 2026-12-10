"""Short-load repeatability with LO-leakage background subtraction (11/03/2026).

Uses the newest two background (RF-off) sweeps and the newest short_bgsub_run1/run2
sweeps in data/11032026, and compares run-to-run stability of amplitude and phase
before and after subtracting the background.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from heterodyne import load_sweep

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "11032026")


def newest(pattern, n=1):
    files = sorted(glob.glob(os.path.join(D, pattern)), key=os.path.getmtime)
    return files[-n:]


def cols(path, prefix=""):
    rows = load_sweep(path)
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array(["ref_" in r["flags"] for r in rows])

    def get(k):
        v = np.array([r.get(k) if isinstance(r.get(k), float) else np.nan for r in rows], float)
        v[bad] = np.nan
        return v
    z = get(prefix + "X_V") + 1j * get(prefix + "Y_V")
    return f, z


def wrap(d):
    return (d + 180) % 360 - 180


def stats(d):
    d = d[~np.isnan(d)]
    return np.std(d), np.max(np.abs(d)), np.median(np.abs(d))


bg1, bg2 = newest("s11_background_freqsweep_1-2GHz_rfoff_*.csv", 2)
run1, = newest("s11_short_bgsub_run1_freqsweep_1-2GHz_rf-10dBm_*.csv")
run2, = newest("s11_short_bgsub_run2_freqsweep_1-2GHz_rf-10dBm_*.csv")
f, B1 = cols(bg1); _, B2 = cols(bg2)
_, z1 = cols(run1); _, z2 = cols(run2)
c1, c2 = z1 - B1, z2 - B1  # both runs corrected with the first background

print("files:", *(os.path.basename(p) for p in (bg1, bg2, run1, run2)), sep="\n  ")
print(f"background |B|: {np.nanmin(abs(B1))*1e3:.3f}-{np.nanmax(abs(B1))*1e3:.3f} mV "
      f"({20*np.log10(np.nanmedian(abs(B1)/abs(z1))):.1f} dB below signal, median)")
dB = abs(B2 - B1)
print(f"background repeat |B2-B1|: median {np.nanmedian(dB)*1e6:.1f} uV, max {np.nanmax(dB)*1e6:.1f} uV "
      f"-> max {20*np.log10(1+np.nanmax(dB/abs(z1))):.3f} dB effect on signal")
for name, a, b in (("raw", z1, z2), ("background-subtracted", c1, c2)):
    da = 20 * np.log10(abs(b) / abs(a))
    dp = wrap(np.degrees(np.angle(b / a)))
    s_a, m_a, _ = stats(da); s_p, m_p, med_p = stats(dp)
    print(f"{name:22s} run2-run1 amplitude: std {s_a:.3f} dB, max {m_a:.3f} dB | "
          f"phase: median |d| {med_p:.0f} deg, max {m_p:.0f} deg")
nz = ~np.isnan(c1)
print(f"valid points {nz.sum()}/{len(f)}")

g = f / 1e9
fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 12))
ax[0].plot(g, 20 * np.log10(abs(z1)), color="0.6", lw=1, label="run 1 raw")
ax[0].plot(g, 20 * np.log10(abs(c1)), color="tab:red", lw=1.3, label="run 1 leakage-subtracted")
ax[0].plot(g, 20 * np.log10(abs(c2)), color="tab:blue", lw=1.0, ls="--", label="run 2 leakage-subtracted")
ax[0].set_ylabel("Amplitude (dBV)"); ax[0].legend(fontsize=8)
ax[0].set_title("Short load, RF -10 dBm, 5 MHz steps, 400 ms/step settle, 5 reads/pt")
ax[1].plot(g, 20 * np.log10(abs(z2) / abs(z1)), color="0.5", lw=1, label="raw run2 - run1")
ax[1].plot(g, 20 * np.log10(abs(c2) / abs(c1)), color="tab:purple", lw=1.3, label="leakage-subtracted run2 - run1")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("Amplitude repeatability (dB)"); ax[1].legend(fontsize=8)
ax[2].plot(g, np.degrees(np.angle(c1)), ".", color="tab:red", ms=3, label="run 1")
ax[2].plot(g, np.degrees(np.angle(c2)), ".", color="tab:blue", ms=3, label="run 2")
ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 90))
ax[2].set_ylabel("Phase (deg), leakage-subtracted"); ax[2].legend(fontsize=8)
ax[3].plot(g, 20 * np.log10(abs(B1)), color="tab:green", lw=1.2, label="background (RF off) before")
ax[3].plot(g, 20 * np.log10(abs(B2)), color="tab:olive", lw=1.0, ls="--", label="background after")
ax[3].plot(g, 20 * np.log10(abs(c1)), color="tab:red", lw=0.8, alpha=0.5, label="short signal (for scale)")
ax[3].set_ylabel("Level (dBV)"); ax[3].set_xlabel("Frequency (GHz)"); ax[3].legend(fontsize=8)
for a in ax:
    a.grid(True, alpha=0.3)
fig.tight_layout()
out = os.path.join(D, "short_stability_bgsub.png")
fig.savefig(out, dpi=120)
print("saved", out)
