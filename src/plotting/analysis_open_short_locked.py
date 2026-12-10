"""Open vs short with all generators reference-locked, raw data (11/03/2026)."""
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


def amp_phase(path):
    rows = load_sweep(path)
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array(["ref_" in r["flags"] for r in rows])
    a = np.array([r["R_dBV"] for r in rows], float); a[bad] = np.nan
    p = np.array([r["phase_deg"] for r in rows], float); p[bad] = np.nan
    return f, a, p


def trend(f, a, win_hz=150e6):
    n = int(round(win_hz / (f[1] - f[0]))) | 1
    return np.array([np.nanmean(a[max(0, i - n // 2): i + n // 2 + 1]) for i in range(len(a))])


def corr(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return np.corrcoef(x[m], y[m])[0, 1]


def wrap(d):
    return (d + 180) % 360 - 180


OPEN = newest("s11_open_locked_freqsweep_1-2GHz_rf-10dBm_*.csv")
S1 = newest("s11_short_bgsub_run1_freqsweep_1-2GHz_rf-10dBm_*.csv")
S2 = newest("s11_short_bgsub_run2_freqsweep_1-2GHz_rf-10dBm_*.csv")
OPEN_PRE = os.path.join(D, "s11_freqsweep_1-2GHz_rf-10dBm_185843.csv")  # open, before reference lock

f, ao, po = amp_phase(OPEN)
_, as1, ps1 = amp_phase(S1)
_, as2, ps2 = amp_phase(S2)
_, aop, _ = amp_phase(OPEN_PRE)
to, ts1 = trend(f, ao), trend(f, as1)
ro, rs1, rs2 = ao - to, as1 - ts1, as2 - trend(f, as2)

print("files:", *(os.path.basename(p) for p in (OPEN, S1, S2, OPEN_PRE)), sep="\n  ")
print(f"mean amplitude: open {np.nanmean(ao):.2f} dBV, short run1 {np.nanmean(as1):.2f}, run2 {np.nanmean(as2):.2f} dBV")
print(f"trend (150 MHz avg) open - short: mean {np.nanmean(to - ts1):+.3f} dB, std {np.nanstd(to - ts1):.3f} dB")
print(f"open - short1  : std {np.nanstd(ao - as1):.2f} dB, max |.| {np.nanmax(abs(ao - as1)):.2f} dB")
print(f"short2 - short1: std {np.nanstd(as2 - as1):.2f} dB, max |.| {np.nanmax(abs(as2 - as1)):.2f} dB  (repeatability)")
print(f"open now - open before lock: std {np.nanstd(ao - aop):.2f} dB, mean {np.nanmean(ao - aop):+.3f} dB")
print(f"ripple correlation: short1 vs short2 {corr(rs1, rs2):+.2f}, open vs short1 {corr(ro, rs1):+.2f}, "
      f"open vs short2 {corr(ro, rs2):+.2f}, open now vs open before lock {corr(ro, aop - trend(f, aop)):+.2f}")
for name, r in (("open", ro), ("short", rs1)):
    x = np.nan_to_num(r - np.nanmean(r)); X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    tau = np.fft.rfftfreq(len(x), d=f[1] - f[0]); k = 1 + np.argmax(X[1:])
    print(f"{name}: ripple period {1/tau[k]/1e6:.1f} MHz ({tau[k]*1e9:.1f} ns), p-p {np.nanmax(r)-np.nanmin(r):.2f} dB")
dp = wrap(po - ps1)
dp = dp[~np.isnan(dp)]
print(f"phase open - short1: median |d| {np.median(abs(dp)):.0f} deg; within 30 deg of 180: {np.mean(abs(abs(dp)-180) < 30)*100:.0f}%")

g = f / 1e9
fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 13))
ax[0].plot(g, ao, color="tab:blue", lw=1.3, label="open")
ax[0].plot(g, as1, color="tab:red", lw=1.3, label="short run 1")
ax[0].plot(g, as2, color="tab:red", lw=0.9, ls="--", alpha=0.7, label="short run 2")
ax[0].plot(g, to, color="tab:blue", lw=0.8, ls=":", label="open trend (150 MHz avg)")
ax[0].plot(g, ts1, color="tab:red", lw=0.8, ls=":", label="short trend")
ax[0].set_ylabel("Amplitude R (dBV)"); ax[0].legend(fontsize=8, ncol=2)
ax[0].set_title("Open vs short, all generators reference-locked, raw data, RF -10 dBm")
ax[1].plot(g, ao - as1, color="tab:purple", lw=1.3, label=f"open - short  (std {np.nanstd(ao - as1):.2f} dB)")
ax[1].plot(g, as2 - as1, color="0.5", lw=1.0, label=f"short run 2 - run 1  (std {np.nanstd(as2 - as1):.2f} dB)")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Amplitude difference (dB)"); ax[1].legend(fontsize=8)
ax[2].plot(g, po, "o", color="tab:blue", ms=3, label="open")
ax[2].plot(g, ps1, "o", color="tab:red", ms=3, label="short run 1")
ax[2].plot(g, ps2, "x", color="tab:red", ms=3, alpha=0.6, label="short run 2")
ax[2].set_ylabel("Phase (deg), raw"); ax[2].legend(fontsize=8, ncol=3)
dp_os, dp_ss = wrap(po - ps1), wrap(ps2 - ps1)
ax[3].plot(g, dp_os, "o", color="tab:purple", ms=3, label="open - short (ideal: +-180)")
ax[3].plot(g, dp_ss, "x", color="0.4", ms=3, label="short run 2 - run 1 (ideal: 0)")
for y in (-180, 0, 180):
    ax[3].axhline(y, color="k", lw=0.6, ls="--" if y else "-")
ax[3].set_ylabel("Phase difference (deg)"); ax[3].set_xlabel("Frequency (GHz)"); ax[3].legend(fontsize=8)
for a in ax[2:]:
    a.set_ylim(-180, 180); a.set_yticks(range(-180, 181, 90))
for a in ax:
    a.grid(True, alpha=0.3)
fig.tight_layout()
out = os.path.join(D, "compare_open_short_locked.png")
fig.savefig(out, dpi=120)
print("saved", out)
