"""Compare open vs short heterodyne sweeps (11/03/2026)."""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import glob, os
import numpy as np
import matplotlib.pyplot as plt
from heterodyne import load_sweep

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "11032026")
OPEN = [os.path.join(D, f"s11_freqsweep_1-2GHz_rf-10dBm_{t}.csv") for t in ("185843", "185344", "185540")]
SHORT = sorted(glob.glob(os.path.join(D, "s11_short_freqsweep_1-2GHz_rf-10dBm_*.csv")))[-1]


def arrays(path):
    rows = load_sweep(path)
    f = np.array([r["freq_Hz"] for r in rows])
    bad = np.array([("ref_" in r["flags"]) for r in rows])
    a = np.array([r["R_dBV"] for r in rows], float); a[bad] = np.nan
    p = np.array([r["phase_deg"] for r in rows], float); p[bad] = np.nan
    return f, a, p


def ripple(f, a, win_hz=150e6):
    """Amplitude minus a moving-average trend (window win_hz), NaN-aware."""
    df = f[1] - f[0]; n = int(round(win_hz / df)) | 1
    trend = np.array([np.nanmean(a[max(0, i - n // 2): i + n // 2 + 1]) for i in range(len(a))])
    return a - trend, trend


def corr(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return np.corrcoef(x[m], y[m])[0, 1]


def wrap(d):
    return (d + 180) % 360 - 180


f, a_o, p_o = arrays(OPEN[0])
_, a_o2, p_o2 = arrays(OPEN[1])
_, a_o3, p_o3 = arrays(OPEN[2])
_, a_s, p_s = arrays(SHORT)
ok = ~(np.isnan(a_o) | np.isnan(a_s))

r_o, t_o = ripple(f, a_o); r_o2, _ = ripple(f, a_o2); r_s, t_s = ripple(f, a_s)
d_so = a_s - a_o
d_oo = a_o2 - a_o

print(f"short file: {os.path.basename(SHORT)}")
print(f"mean amplitude: open {np.nanmean(a_o):.2f} dBV, short {np.nanmean(a_s):.2f} dBV")
print(f"short - open : mean {np.nanmean(d_so):+.2f} dB, std {np.nanstd(d_so):.2f} dB, max |.| {np.nanmax(abs(d_so)):.2f} dB")
print(f"open - open  : mean {np.nanmean(d_oo):+.2f} dB, std {np.nanstd(d_oo):.2f} dB, max |.| {np.nanmax(abs(d_oo)):.2f} dB")
print(f"trend (150 MHz avg) short-open: mean {np.nanmean(t_s - t_o):+.2f} dB, std {np.nanstd(t_s - t_o):.2f} dB")
print(f"ripple p-p: open {np.nanmax(r_o)-np.nanmin(r_o):.2f} dB, short {np.nanmax(r_s)-np.nanmin(r_s):.2f} dB")
print(f"ripple correlation: open vs open repeat {corr(r_o, r_o2):+.2f}, open vs short {corr(r_o, r_s):+.2f}")

# dominant ripple period from FFT of the open ripple (NaNs -> 0)
for name, r in (("open", r_o), ("short", r_s)):
    x = np.nan_to_num(r - np.nanmean(r)); X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    tau = np.fft.rfftfreq(len(x), d=f[1] - f[0]); k = 1 + np.argmax(X[1:])
    print(f"{name}: dominant ripple period {1/tau[k]/1e6:.1f} MHz -> path-delay difference {tau[k]*1e9:.1f} ns")

dp_so = wrap(p_s - p_o); dp_oo = wrap(p_o2 - p_o)
for name, d in (("short - open", dp_so), ("open - open", dp_oo)):
    d = d[~np.isnan(d)]
    print(f"phase {name}: |median| {np.median(abs(d)):.0f} deg, within +-30 deg of 180: {np.mean(abs(abs(d) - 180) < 30)*100:.0f}%, "
          f"within +-30 deg of 0: {np.mean(abs(d) < 30)*100:.0f}%")

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
g = f / 1e9
ax[0].plot(g, a_o, color="tab:blue", lw=1.2, label="open")
ax[0].plot(g, a_s, color="tab:red", lw=1.2, label="short")
ax[0].plot(g, t_o, color="tab:blue", lw=0.8, ls="--", alpha=0.6, label="open trend (150 MHz avg)")
ax[0].plot(g, t_s, color="tab:red", lw=0.8, ls="--", alpha=0.6, label="short trend")
ax[0].set_ylabel("Amplitude R (dBV)"); ax[0].legend(fontsize=8, ncol=2)
ax[0].set_title("Open vs short, RF -10 dBm (uncalibrated)")
ax[1].plot(g, d_so, color="tab:purple", lw=1.2, label="short - open")
ax[1].plot(g, d_oo, color="gray", lw=1.0, label="open - open (repeat)")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Amplitude difference (dB)"); ax[1].legend(fontsize=8)
ax[2].plot(g, dp_so, ".", color="tab:purple", ms=3, label="short - open")
ax[2].plot(g, dp_oo, ".", color="gray", ms=3, label="open - open (repeat)")
ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 90))
ax[2].set_ylabel("Phase difference (deg)"); ax[2].set_xlabel("Frequency (GHz)"); ax[2].legend(fontsize=8)
for a in ax:
    a.grid(True, alpha=0.3)
fig.tight_layout()
out = os.path.join(D, "compare_open_short_1-2GHz_rf-10dBm.png")
fig.savefig(out, dpi=120); print("saved", out)
