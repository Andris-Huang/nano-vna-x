"""Summary figures -> summary/figures/ (see summary/figures/README.md). RdBu colours throughout.

  fig1_thru_calibration_s21.png    20 dB thru (S21 calibration standard, 11/04 run1): |S21| and phase
  fig2_dut_s21_thru_deembedded.png DUT S21 = DUT / 20 dB thru (11/04 run1), receiver compression corrected:
                                    |S21| vs DUT input power with the FieldFox SA, and S21 phase vs f
  fig3_sol_calibration.png         SOL standards (11/04 run1, latest set): raw |S| (dBV) and phase, Smith chart
                                    with the corrected standards and the DUT S11
  fig4_hd2_vs_sa.png               HD2 vs DUT input power: lock-in (11/06 30 dB set) vs FieldFox SA

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe make_summary_figures.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cal_osl import error_terms, gamma
from cal_run1_osl import load_complex
from cal_s21 import load as load_s21

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(HERE, "data")
RUN1 = os.path.join(DATA, "11042026", "run1")
LT = os.path.join(DATA, "lumped_test_v0")
OUT = os.path.join(HERE, "summary", "figures")
os.makedirs(OUT, exist_ok=True)

DBV_TO_DBM = 13.0103
SA_PAD = 20.0
RDBU = plt.get_cmap("RdBu_r")  # low (power or frequency) blue -> high red; the pale centre is skipped


def rdbu(n):
    """n RdBu_r colours, skipping the pale centre (0.33..0.67) so every line reads on white."""
    nb = (n + 1) // 2
    hi = 0.3 if n <= 5 else 0.33
    u = np.r_[np.linspace(0.0, hi, nb), np.linspace(1 - hi, 1.0, n - nb)[::-1][::-1]] if n > 1 else np.array([0.0])
    return [RDBU(x) for x in u]


def power_colors(powers):
    return dict(zip(powers, rdbu(len(powers))))


def db(z):
    return 20 * np.log10(np.abs(z))


def unwrap_nan(z):
    ph = np.full(len(z), np.nan)
    ok = np.isfinite(z)
    ph[ok] = np.degrees(np.unwrap(np.angle(z[ok])))
    return ph


def ffl(name):
    d = pd.read_csv(os.path.join(LT, "components_fieldfox", name)).drop_duplicates("freq_Hz").sort_values("freq_Hz")
    return lambda x: np.interp(x, d.freq_Hz.values, d.mag_dB.values)


SHORT = ffl("s21_shortcable_1GHz_slices_190733.csv")
LONG = ffl("s21_longcable_225236.csv")
C_PATH = ffl("s21_longcable_splitter_shortcable_224652.csv")   # long cable + 4-way splitter + short cable
# DUT input path for the 11/04 S21 run. The 5.5 dB "line loss" (user, 11/04 ~21:30) leaves the lock-in
# compression curve 2-3 dB to the right of the SA's. The FieldFox-measured long cable + 4-way splitter +
# short cable (11/06 config C) puts it on top of the SA's. Its ripple does not hold in situ (see README),
# so its 1-1.5 GHz median is used.
INPUT_LOSS_1104 = -float(np.median(C_PATH(np.linspace(1.0e9, 1.5e9, 501))))


def load_sa():
    """FieldFox SA run (setup A): ESG -> short cable -> DUT -> long cable -> 20 dB -> SA, de-embedded."""
    d = np.load(os.path.join(LT, "dut_fieldfox_sa", "amp_harm_full_203342.npz"))
    c = {k: i for i, k in enumerate(d["columns"])}
    fs, ps = d["freqs"], d["powers"]
    A = lambda k: d["rows"][:, c[k]].reshape(len(fs), len(ps))
    pin = ps[None, :] + SHORT(fs)[:, None]
    po1 = A("h1_dBm") + SA_PAD - LONG(fs)[:, None]
    po2 = A("h2_dBm") + SA_PAD - LONG(2 * fs)[:, None]
    return dict(f=fs, pin=pin, po1=po1, po2=po2, gain=po1 - pin, hd2=po2 - po1)


SA = load_sa()
FCOL = dict(zip(SA["f"], rdbu(len(SA["f"]))))         # SA frequencies, 1.00 GHz blue -> 1.50 GHz red


def sa_at(arr, k, pin):
    return np.interp(pin, SA["pin"][k], arr[k], left=np.nan, right=np.nan)


# =====================================================================================================
# 11/04 run1 thrus and DUT (S21)
# =====================================================================================================
THRUS = [("s21_20dB", 20.0), ("s21_10dB", 10.0), ("s21_base", 0.0)]
thru = {lab: load_s21(RUN1, lab) for lab, _ in THRUS}
dut = load_s21(RUN1, "s21_dut")
P11 = sorted(set(dut) & set(thru["s21_20dB"]))
f11 = dut[P11[0]][0]
F11 = f11 / 1e9
PC4 = power_colors(P11)


def compression_map():
    """Receiver (mixer) compression vs measured IF level, from the 0/10/20 dB thrus at the SAME RF power:
    everything before the pad is common, so only the mixer level differs."""
    ms, comp = [], []
    for lab, att in THRUS:
        for p in P11:
            m = db(thru[lab][p][1])
            ms.append(m)
            comp.append(db(thru["s21_20dB"][p][1]) + (20.0 - att) - m)
    ms, comp = np.array(ms), np.array(comp)
    lv = np.arange(-45.0, -9.0, 1.0)
    med = np.array([np.nanmedian(comp[np.abs(ms - v) <= 0.75]) if np.sum(np.abs(ms - v) <= 0.75) > 20 else np.nan
                    for v in lv])
    ok = np.isfinite(med)
    return lv[ok], np.maximum.accumulate(np.clip(med[ok], 0, None))


CLV, CMED = compression_map()


def decompress(m_dbv):
    m = np.asarray(m_dbv, float)
    return m + np.interp(m, CLV, CMED, left=0.0, right=CMED[-1])


S21 = {}
for p in P11:
    zt, zd = thru["s21_20dB"][p][1], dut[p][1]
    S21[p] = dict(raw=db(zd) - db(zt), mag=decompress(db(zd)) - decompress(db(zt)), ph=unwrap_nan(zd / zt),
                  pin=p - INPUT_LOSS_1104)


def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for p in P11:
        z = thru["s21_20dB"][p][1]
        ax[0].plot(F11, db(z) + DBV_TO_DBM - p, color=PC4[p], lw=1.4, label=f"RF {p:+g} dBm")
        ph = unwrap_nan(z)
        ax[1].plot(F11, ph - ph[np.isfinite(ph)][0], color=PC4[p], lw=1.4, label=f"RF {p:+g} dBm")
    ph = unwrap_nan(thru["s21_20dB"][P11[0]][1]); ok = np.isfinite(ph)
    k = np.polyfit(f11[ok], ph[ok], 1)[0]
    ax[0].set_title("|S21| of the 20 dB thru (lock-in power re RF setting)")
    ax[0].set_ylabel("|S21| (dB)")
    ax[1].set_title(f"Phase of the 20 dB thru (unwrapped, re 1 GHz): {k * 1e9:.0f} deg/GHz = {-k / 360 * 1e9:.2f} ns")
    ax[1].set_ylabel("phase (deg)")
    for a in ax:
        a.set_xlabel("f (GHz)"); a.grid(True, alpha=0.3); a.legend(fontsize=9)
    fig.suptitle("S21 calibration standard: thru with 20 dB pad (11/04 run1, shared LO, 1-2 GHz, 201 pts)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_thru_calibration_s21.png"), dpi=130)
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    a = ax[0]
    resid = {p: [] for p in P11}
    for k, fk in enumerate(SA["f"]):
        fg = fk / 1e9
        a.plot(SA["pin"][k], SA["gain"][k], "--", color=FCOL[fk], lw=1.1)
        i = int(np.argmin(np.abs(f11 - fk)))
        a.plot([S21[p]["pin"] for p in P11], [S21[p]["mag"][i] for p in P11], "-o", color=FCOL[fk], ms=5, lw=1.2,
               label=f"{fg:.2f} GHz")
        for p in P11:
            resid[p].append(S21[p]["mag"][i] - sa_at(SA["gain"], k, S21[p]["pin"]))
    med = {p: float(np.nanmedian(v)) for p, v in resid.items() if np.isfinite(v).any()}
    a.plot([], [], "k--", lw=1.1, label="FieldFox SA (dashed)")
    a.set_title(f"|S21| vs DUT input power: lock-in solid + markers, FieldFox SA dashed\n"
                f"P_in = RF \u2212 {INPUT_LOSS_1104:.1f} dB (long cable + 4-way splitter + short cable); "
                f"lock-in \u2212 SA median " + " / ".join(f"{v:+.1f}" for v in med.values()) + " dB", fontsize=10)
    a.set_xlabel("P_in at DUT (dBm)"); a.set_ylabel("|S21| (dB)")
    a.legend(fontsize=7, ncol=2)

    a = ax[1]
    for p in P11:
        a.plot(F11, S21[p]["ph"], color=PC4[p], lw=1.4, label=f"RF {p:+g} dBm")
    ph = S21[P11[0]]["ph"]; ok = np.isfinite(ph)
    k1 = np.polyfit(f11[ok], ph[ok], 1)[0]
    a.set_title(f"S21 phase re thru (unwrapped): {k1 * 1e9:.0f} deg/GHz \u2192 {-k1 / 360 * 1e9:.2f} ns "
                f"longer than the thru", fontsize=10)
    a.set_xlabel("f (GHz)"); a.set_ylabel("phase (deg)")
    a.legend(fontsize=9)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.suptitle("DUT S21, thru-de-embedded (11/04 run1: input path \u2192 DUT \u2192 20 dB \u2192 mixer, "
                 "receiver compression corrected) vs FieldFox SA (11/06 setup A)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_dut_s21_thru_deembedded.png"), dpi=130)
    plt.close(fig)
    return med


# =====================================================================================================
# SOL (11/04 run1)
# =====================================================================================================
def smith_grid(a):
    th = np.linspace(0, 2 * np.pi, 400)
    for rr in (0.2, 0.5, 1, 2, 5):
        c, rad = rr / (1 + rr), 1 / (1 + rr)
        a.plot(c + rad * np.cos(th), rad * np.sin(th), color="0.88", lw=0.7, zorder=0)
    for xx in (0.2, 0.5, 1, 2, 5):
        for sgn in (1, -1):
            zc = (1 + 1j * sgn / xx) + (1 / xx) * np.exp(1j * th)
            zc = np.where(np.abs(zc) <= 1.0001, zc, np.nan)
            a.plot(zc.real, zc.imag, color="0.88", lw=0.7, zorder=0)
    a.plot([-1, 1], [0, 0], color="0.88", lw=0.7, zorder=0)
    a.plot(np.cos(th), np.sin(th), color="0.4", lw=1, zorder=0)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s, g in (("S", -1), ("O", 1), ("L", 0)):
        a.plot(g, 0, "o", ms=12, mfc="none", mec="k", mew=1.5, zorder=6)
        a.annotate(s, (g, 0), xytext=(0, -22), textcoords="offset points", ha="center", fontsize=11, weight="bold")


def fig3():
    cal = load_complex(RUN1)
    pw = sorted(set.intersection(*(set(cal[s]) for s in ("short", "open", "load", "dut"))))
    F = cal["short"][pw[0]][0] / 1e9
    E = {p: error_terms(*(cal[s][p][1] for s in ("short", "open", "load"))) for p in pw}
    G = {p: gamma(cal["dut"][p][1], *E[p]) for p in pw}
    ideal = {"short": -1, "open": 1, "load": 0}
    scol = {"short": RDBU(0.0), "open": RDBU(0.15), "load": RDBU(0.3)}
    dcol = dict(zip(pw, [RDBU(x) for x in (0.72, 0.82, 0.91, 1.0)]))
    pc_, pq = pw[0], pw[1]                         # cal at +5 dBm, standards re-measured at +8 dBm
    k = 10 ** (-(pq - pc_) / 20)
    chk = {s: gamma(cal[s][pq][1] * k, *E[pc_]) for s in ideal}
    res = {s: float(np.nanmedian(np.abs(chk[s] - ideal[s]))) for s in ideal}

    fig, ax = plt.subplots(1, 3, figsize=(21, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for s in ("short", "open", "load"):
        z = cal[s][pc_][1]
        ax[0].plot(F, db(z), color=scol[s], lw=1.4, label=s)
        ax[1].plot(F, unwrap_nan(z), color=scol[s], lw=1.4, label=s)
    ax[0].set_title(f"SOL standards, raw |S11| (lock-in, RF {pc_:+g} dBm)")
    ax[0].set_ylabel("|S11| raw (dBV)")
    ax[1].set_title(f"SOL standards, raw phase (unwrapped, RF {pc_:+g} dBm)")
    ax[1].set_ylabel("phase (deg)")
    for a in ax[:2]:
        a.set_xlabel("f (GHz)"); a.grid(True, alpha=0.3); a.legend(fontsize=9)

    a = ax[2]
    smith_grid(a)
    for s in ("open", "short", "load"):
        a.plot(chk[s].real, chk[s].imag, "-", color=scol[s], lw=1.0,
               label=f"{s}, calibrated: |\u0394\u0393| median {res[s]:.3f}")
    for p in pw:
        a.plot(G[p].real, G[p].imag, "-", color=dcol[p], lw=1.6, label=f"DUT S11, RF {p:+g} dBm")
    a.set_xlim(-1.25, 1.25); a.set_ylim(-1.15, 1.15)
    a.set_title(f"Calibrated standards (cal at RF {pc_:+g} dBm, standards re-measured at {pq:+g} dBm)\n"
                f"and DUT S11 (each power with its own cal); 1-2 GHz", fontsize=10)
    a.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.suptitle("S11 one-port SOL calibration, 11/04 run1 (latest SOL set): shared LO, LO+offset +15 dBm, "
                 "1-2 GHz, 201 pts; ideal S = \u22121, O = +1, L = 0. No FieldFox S11 of the DUT exists.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_sol_calibration.png"), dpi=130)
    plt.close(fig)
    return res, {p: float(np.nanmedian(db(G[p]))) for p in pw}


# =====================================================================================================
# HD2 (11/06 30 dB set) vs SA
# =====================================================================================================
REF_POWERS = (6.0, 8.0)       # powers used for the SA-referenced 2f/f transfer correction; others held out


def fig4():
    lk = pd.read_csv(os.path.join(LT, "analysis", "lockin_deembedded_30dB.csv"))
    pw = sorted(lk.rf_setting_dBm.unique())
    fs = SA["f"]
    H = np.full((len(pw), len(fs)), np.nan); PIN = H.copy(); DH = H.copy()
    for n, p in enumerate(pw):
        for k, fk in enumerate(fs):
            r = lk[(lk.rf_setting_dBm == p) & np.isclose(lk.freq_Hz, fk)]
            H[n, k], PIN[n, k] = r.HD2_dBc.values[0], r.P_in_dBm.values[0]
            DH[n, k] = H[n, k] - sa_at(SA["hd2"], k, PIN[n, k])
    ref = np.isin(pw, REF_POWERS)
    K = np.nanmean(DH[ref], axis=0)
    Hc, DHc = H - K[None, :], DH - K[None, :]
    rms = lambda x: float(np.sqrt(np.nanmean(x ** 2)))
    stats = dict(before_held=rms(DH[~ref]), after_held=rms(DHc[~ref]),
                 med_after={p: float(np.nanmedian(DHc[n])) for n, p in enumerate(pw)}, K=K)

    fig, a = plt.subplots(figsize=(9.5, 7))
    for k, fk in enumerate(fs):
        a.plot(SA["pin"][k], SA["hd2"][k], "--", color=FCOL[fk], lw=1.1)
        a.plot(PIN[:, k], Hc[:, k], "-o", color=FCOL[fk], ms=5, lw=1.3, label=f"{fk / 1e9:.2f} GHz")
    a.plot([], [], "k--", lw=1.1, label="FieldFox SA (dashed)")
    a.set_title("HD2 vs input power: lock-in solid + markers, FieldFox SA dashed\n"
                f"lock-in de-embedded + SA-referenced 2f/f correction (from RF +6/+8 dBm; "
                f"held-out rms {stats['before_held']:.1f} \u2192 {stats['after_held']:.1f} dB)", fontsize=10)
    a.set_xlabel("P_in at DUT (dBm, de-embedded)"); a.set_ylabel("HD2 (dBc)")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_hd2_vs_sa.png"), dpi=130)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    fig1()
    m2 = fig2()
    r3, s11 = fig3()
    st = fig4()
    print(f"input loss used for 11/04 S21: {INPUT_LOSS_1104:.2f} dB")
    print("S21 medians (dB):", {p: round(float(np.nanmedian(S21[p]["mag"])), 2) for p in P11})
    print("lock-in - SA |S21| median per power (inside SA range):", {p: round(v, 2) for p, v in m2.items()})
    print("SOL cross-check |dGamma| median:", r3, " DUT |S11| medians:", {p: round(v, 2) for p, v in s11.items()})
    print("HD2 held-out rms before %.2f after %.2f; median after:" % (st["before_held"], st["after_held"]),
          {p: round(v, 1) for p, v in st["med_after"].items()})
