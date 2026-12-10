"""Short-load sweeps with all generators reference-locked, raw lock-in data
(no LO-leakage background subtraction), 11/03/2026."""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from heterodyne import load_sweep

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "11032026")


def newest(pattern):
    return sorted(glob.glob(os.path.join(D, pattern)), key=os.path.getmtime)[-1]


def raw(path):
    rows = load_sweep(path)
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array(["ref_" in r["flags"] for r in rows])
    z = np.array([r["X_V"] + 1j * r["Y_V"] if isinstance(r["X_V"], float) else np.nan for r in rows])
    z[bad] = np.nan
    return f, z


def wrap(d):
    return (d + 180) % 360 - 180


run1 = newest("s11_short_bgsub_run1_freqsweep_1-2GHz_rf-10dBm_*.csv")
run2 = newest("s11_short_bgsub_run2_freqsweep_1-2GHz_rf-10dBm_*.csv")
pre = os.path.join(D, "s11_short_freqsweep_1-2GHz_rf-10dBm_190519.csv")  # before reference lock
f, z1 = raw(run1); _, z2 = raw(run2); _, z0 = raw(pre)
a1, a2, a0 = (20 * np.log10(np.abs(z)) for z in (z1, z2, z0))
p1, p2 = np.degrees(np.angle(z1)), np.degrees(np.angle(z2))
da, dp = a2 - a1, wrap(p2 - p1)
ok = ~np.isnan(da)

print(f"valid points {ok.sum()}/{len(f)}")
print(f"raw amplitude run2-run1: std {np.nanstd(da):.3f} dB, max {np.nanmax(np.abs(da)):.3f} dB, "
      f"median |d| {np.nanmedian(np.abs(da)):.3f} dB")
print(f"raw phase run2-run1: median |d| {np.nanmedian(np.abs(dp)):.0f} deg, max {np.nanmax(np.abs(dp)):.0f} deg")
print(f"locked (run1) vs pre-lock short: amplitude mean diff {np.nanmean(a1 - a0):+.3f} dB, std {np.nanstd(a1 - a0):.3f} dB")

g = f / 1e9
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
ax[0].plot(g, a1, color="tab:red", lw=1.3, label="run 1 (generators locked)")
ax[0].plot(g, a2, color="tab:blue", lw=1.0, ls="--", label="run 2 (generators locked)")
ax[0].plot(g, a0, color="0.55", lw=0.9, ls=":", label="earlier short, before reference lock")
ax[0].set_ylabel("Amplitude R (dBV)")
ax[0].set_title("Short load, raw lock-in data (no leakage subtraction), RF -10 dBm, 5 MHz steps")
ax[0].legend(fontsize=8)
ax[1].plot(g, da, color="tab:purple", lw=1.2, label=f"run 2 - run 1  (std {np.nanstd(da):.3f} dB)")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Amplitude repeatability (dB)"); ax[1].legend(fontsize=8)
ax[2].plot(g, p1, ".", color="tab:red", ms=3, label="run 1")
ax[2].plot(g, p2, ".", color="tab:blue", ms=3, label="run 2")
ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 90))
ax[2].set_ylabel("Phase (deg)"); ax[2].set_xlabel("Frequency (GHz)"); ax[2].legend(fontsize=8)
for a in ax:
    a.grid(True, alpha=0.3)
fig.tight_layout()
out = os.path.join(D, "short_locked_raw.png")
fig.savefig(out, dpi=120)
print("saved", out)
