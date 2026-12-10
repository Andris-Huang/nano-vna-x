"""De-embed the lock-in DUT S21 (fundamental + 2nd harmonic) and compare it with the FieldFox SA run.
All inputs come from data/lumped_test_v0/ (see its README.md). Magnitudes only: the lock-in phase is
relative to the reference mixer, so absolute S21 phase is not available. The phase panel shows AM-PM
(phase vs power), where all fixed paths cancel.

    python deembed_lumped_v0.py                                   # 30 dB set (primary)
    python deembed_lumped_v0.py --set dut_lockin_20dB --pad 20    # 20 dB set (cross-check)

Lock-in chain (config B):
  .12 -> [C: long cable + 4-way splitter + short cable] -> DUT -> [pad] -> [short cable] -> mixer RF
  mixer LO = ESG .10 at F + 25 kHz, +15 dBm (fixed); IF -> long cable -> SR830
  P_in(f)   = P_RF setting + |S21_C(f)|                      (FieldFox, components C)
  P_IF      = R_dBV + 13.01 + IF_Z_DB                         (IF_Z_DB = -6.02: high-Z SR830 vs 50-ohm SA in the mixer cal;
                                                               without it the lock-in gain sits ~+7.6 dB above the SA)
  P_mix(F)  = P_IF - G_mix(F)                                 (mixer conversion, LO +10 dBm, small signal)
  P_out(F)  = P_mix(F) - |S21_short(F)| + pad                 (short cable FieldFox E; pad nominal)
  S21_f     = P_out(f) - P_in(f);   HD2 = P_out(2f) - P_out(f)   (2f <= 3 GHz, the mixer grid limit)
FieldFox SA chain (config A): ESG -> short cable -> DUT -> long cable -> 20 dB -> SA
  P_in = generator + |S21_short(f)|;  P_out(F) = SA + 20 + |S21_long(F)|
Comparison at matched input power: the SA curve is interpolated to each lock-in point's de-embedded P_in.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(HERE, "data", "lumped_test_v0")
FF = os.path.join(BASE, "components_fieldfox")
C_FILE = os.path.join(FF, "s21_longcable_splitter_shortcable_224652.csv")
SHORT_FILE = os.path.join(FF, "s21_shortcable_1GHz_slices_190733.csv")
LONG_FILE = os.path.join(FF, "s21_longcable_225236.csv")
MIXER = os.path.join(BASE, "receiver_mixer", "mixer_full_193158.npz")
SA = os.path.join(BASE, "dut_fieldfox_sa", "amp_harm_full_203342.npz")
DBV_TO_DBM = 13.0103
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # ordinal blue: low -> high power
SA_COL = "#e8590c"


def ff_db(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    f, i = np.unique(d["freq_Hz"], return_index=True)          # drop duplicated window edges
    return lambda x: np.interp(x, f, d["mag_dB"][i])


def mixer_gain(lo_index=-1):
    d = np.load(MIXER)
    nL, nR, nF = len(d["p_lo"]), len(d["p_rf"]), len(d["f_rf"])
    G0 = d["rows"][:, 7].reshape(nL, nR, nF)[lo_index, :4, :].mean(axis=0)   # small signal
    fr = d["f_rf"]
    def g(x):
        x = np.asarray(x, float)
        out = np.interp(x, fr, G0)
        return np.where((x >= fr[0] - 1) & (x <= fr[-1] + 1), out, np.nan)
    return g, float(d["p_lo"][lo_index])


def load_lockin(folder, label):
    d = load_powers(folder, label)
    p = np.array(list(d))
    f = np.array([r["freq_Hz"] for r in d[p[-1]][1]])
    z = np.array([[r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows]
                  for _, rows in d.values()])
    return p, f, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dut_lockin_30dB")
    ap.add_argument("--pad", type=float, default=30.0, help="nominal pad after the DUT in the lock-in setup (dB)")
    ap.add_argument("--sa-pad", type=float, default=20.0)
    ap.add_argument("--if-z-db", type=float, default=-6.02,
                    help="added to the lock-in dBm: -6.02 = SR830 10 Mohm input reads the open-circuit voltage of the mixer's "
                         "50-ohm IF port (2x the voltage into the 50-ohm SA used for the mixer calibration); 0 = no correction")
    a = ap.parse_args()
    folder = os.path.join(BASE, a.set)
    out = os.path.join(BASE, "analysis")
    os.makedirs(out, exist_ok=True)
    tag = a.set.replace("dut_lockin_", "")

    C, SHORT, LONG = ff_db(C_FILE), ff_db(SHORT_FILE), ff_db(LONG_FILE)
    Gmix, lo_used = mixer_gain()

    # ---- lock-in ----
    p1, f, z1 = load_lockin(folder, "s21_dut")
    p2, f2, z2 = load_lockin(folder, "s21_dut_h2")
    assert np.array_equal(p1, p2) and np.allclose(f, f2)
    P_in = p1[:, None] + C(f)[None, :]                                        # [power, f]
    def p_out(z, F):
        return 20 * np.log10(np.abs(z)) + DBV_TO_DBM + a.if_z_db - Gmix(F) - SHORT(F) + a.pad
    Po1 = p_out(z1, f)
    Po2 = p_out(z2, 2 * f)
    S21 = Po1 - P_in
    S21_raw = Po1 - p1[:, None]                       # input path NOT de-embedded (for the ripple check)
    HD2 = Po2 - Po1
    ampm = np.degrees(np.angle(z1 / z1[0]))           # phase vs lowest power (fixed paths cancel)

    # ---- FieldFox SA (amplifier run) ----
    d = np.load(SA)
    c = {k: i for i, k in enumerate(d["columns"])}
    fs, ps = d["freqs"], d["powers"]
    A = lambda k: d["rows"][:, c[k]].reshape(len(fs), len(ps))
    sa_pin = ps[None, :] + SHORT(fs)[:, None]
    sa_po1 = A("h1_dBm") + a.sa_pad - LONG(fs)[:, None]
    sa_po2 = A("h2_dBm") + a.sa_pad - LONG(2 * fs)[:, None]
    sa_g, sa_hd2 = sa_po1 - sa_pin, sa_po2 - sa_po1
    sa_g0 = sa_g[:, :4].mean(axis=1)

    idx = np.array([int(np.argmin(abs(f - x))) for x in fs])
    def at_sa(arr_sa, k, pin):                          # SA quantity at a given P_in (NaN outside range)
        return np.interp(pin, sa_pin[k], arr_sa[k], left=np.nan, right=np.nan)
    dG = np.array([[S21[n, i] - at_sa(sa_g, k, P_in[n, i]) for k, i in enumerate(idx)] for n in range(len(p1))])
    dH = np.array([[HD2[n, i] - at_sa(sa_hd2, k, P_in[n, i]) for k, i in enumerate(idx)] for n in range(len(p1))])
    dPo2 = np.array([[Po2[n, i] - at_sa(sa_po2, k, P_in[n, i]) for k, i in enumerate(idx)] for n in range(len(p1))])

    cm = plt.get_cmap("viridis")
    g = f / 1e9
    xl = "P_in at DUT (dBm, de-embedded)"

    # ================= Figure 1: fundamental S21 =================
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a0 = ax[0, 0]
    a0.plot(g, S21_raw[-1], color="0.75", lw=1, label=f"RF {p1[-1]:+g} dBm, input path NOT de-embedded")
    for n, p in enumerate(p1):
        a0.plot(g, S21[n], color=RAMP[n], lw=1.4, label=f"lock-in RF {p:+g} dBm")
    a0.plot(fs / 1e9, sa_g0, "s", color=SA_COL, ms=7, mec="white", label="FieldFox SA, small-signal gain")
    a0.set_title(f"De-embedded |S21| at f — lock-in ({tag} pad) vs FieldFox SA")
    a0.set_xlabel("f (GHz)"); a0.set_ylabel("|S21| (dB)"); a0.legend(fontsize=7, ncol=2, loc="lower left")
    a1 = ax[0, 1]
    for k, i in enumerate(idx):
        col = cm(k / (len(fs) - 1))
        a1.plot(sa_pin[k], sa_g[k], "--", color=col, lw=1.2)
        a1.plot(P_in[:, i], S21[:, i], "o-", color=col, ms=5, label=f"{fs[k]/1e9:.2f} GHz")
    a1.set_title("Gain vs input power: lock-in solid + markers, SA dashed")
    a1.set_xlabel(xl); a1.set_ylabel("gain (dB)"); a1.legend(fontsize=7, ncol=2)
    a2 = ax[1, 0]
    for n, p in enumerate(p1):
        a2.plot(fs / 1e9, dG[n], "o-", color=RAMP[n], ms=5, label=f"RF {p:+g} dBm")
    a2.axhline(0, color="0.4", lw=0.8)
    a2.set_title("Lock-in − SA gain at the same input power")
    a2.set_xlabel("f (GHz)"); a2.set_ylabel("Δ gain (dB)"); a2.legend(fontsize=7)
    a3 = ax[1, 1]
    for k, i in enumerate(idx):
        a3.plot(P_in[:, i], ampm[:, i], "o-", color=cm(k / (len(fs) - 1)), ms=5)
    a3.axhline(0, color="0.4", lw=0.8)
    a3.set_title(f"AM-PM (lock-in): phase at f relative to RF {p1[0]:+g} dBm")
    a3.set_xlabel(xl); a3.set_ylabel("Δ phase (deg)")
    for x in ax.flat:
        x.grid(alpha=.3)
    fig.suptitle(f"lumped_test_v0 — DUT fundamental S21, de-embedded (input path C, {a.pad:g} dB pad, short cable, "
                 f"mixer G0 at LO {lo_used:+g} dBm, IF {a.if_z_db:+.2f} dB high-Z)", fontsize=11)
    fig.tight_layout()
    png1 = os.path.join(out, f"s21_fundamental_deembedded_{tag}.png")
    fig.savefig(png1, dpi=110); plt.close(fig)

    # ================= Figure 2: HD2 =================
    hs = 2 * f <= 3e9 + 1
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a0 = ax[0, 0]
    for k, i in enumerate(idx):
        col = cm(k / (len(fs) - 1))
        a0.plot(sa_pin[k], sa_hd2[k], "--", color=col, lw=1.2)
        a0.plot(P_in[:, i], HD2[:, i], "o-", color=col, ms=5, label=f"{fs[k]/1e9:.2f} GHz")
    a0.set_title("HD2 vs input power: lock-in solid + markers, SA dashed")
    a0.set_xlabel(xl); a0.set_ylabel("HD2 (dBc)"); a0.legend(fontsize=7, ncol=2)
    a1 = ax[0, 1]
    for n, p in enumerate(p1):
        a1.plot(g[hs], HD2[n][hs], color=RAMP[n], lw=1.4, label=f"lock-in RF {p:+g} dBm")
        sa_m = [at_sa(sa_hd2, k, P_in[n, i]) for k, i in enumerate(idx)]
        a1.plot(fs / 1e9, sa_m, "s", color=RAMP[n], ms=7, mec=SA_COL, mew=1.5)
    a1.plot([], [], "s", color="0.6", mec=SA_COL, mew=1.5, label="SA at the same P_in (squares)")
    a1.set_title("HD2 vs frequency (2f ≤ 3 GHz: mixer-calibration limit)")
    a1.set_xlabel("f (GHz, fundamental)"); a1.set_ylabel("HD2 (dBc)"); a1.legend(fontsize=7, loc="lower right")
    a2 = ax[1, 0]
    for n, p in enumerate(p1):
        a2.plot(fs / 1e9, dH[n], "o-", color=RAMP[n], ms=5, label=f"RF {p:+g} dBm")
    a2.axhline(0, color="0.4", lw=0.8)
    a2.set_title("Lock-in − SA HD2 at the same input power")
    a2.set_xlabel("f (GHz)"); a2.set_ylabel("Δ HD2 (dB)"); a2.legend(fontsize=7)
    a3 = ax[1, 1]
    for k, i in enumerate(idx):
        col = cm(k / (len(fs) - 1))
        a3.plot(sa_pin[k], sa_po2[k], "--", color=col, lw=1.2)
        a3.plot(P_in[:, i], Po2[:, i], "o-", color=col, ms=5)
    a3.set_title("2f output power at the DUT output: lock-in solid, SA dashed")
    a3.set_xlabel(xl); a3.set_ylabel("P_out(2f) (dBm)")
    for x in ax.flat:
        x.grid(alpha=.3)
    fig.suptitle(f"lumped_test_v0 — DUT HD2, de-embedded lock-in ({tag} pad) vs FieldFox SA", fontsize=11)
    fig.tight_layout()
    png2 = os.path.join(out, f"hd2_deembedded_{tag}.png")
    fig.savefig(png2, dpi=110); plt.close(fig)

    # ---- table ----
    csvp = os.path.join(out, f"lockin_deembedded_{tag}.csv")
    with open(csvp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rf_setting_dBm", "freq_Hz", "P_in_dBm", "P_out_f_dBm", "S21_f_dB", "P_out_2f_dBm", "HD2_dBc", "ampm_deg"])
        for n, p in enumerate(p1):
            for i in range(len(f)):
                w.writerow([p, f"{f[i]:.0f}"] + [f"{v:.3f}" for v in (P_in[n, i], Po1[n, i], S21[n, i], Po2[n, i],
                                                                     HD2[n, i] if hs[i] else np.nan, ampm[n, i])])

    # ---- summary ----
    m12 = (f >= 1e9) & (f <= 2e9)
    def rip(x):
        x = x[np.isfinite(x)]
        return np.std(x - np.polyval(np.polyfit(np.arange(len(x)), x, 2), np.arange(len(x)))) if len(x) > 10 else np.nan
    print(f"set {a.set}: pad {a.pad:g} dB, mixer G0 at LO {lo_used:+g} dBm, IF_Z {a.if_z_db:+g} dB")
    print(" RF  | P_in median (min..max) | S21 median 1-1.5 / 1.5-2 GHz | ripple rms raw -> de-emb | dGain vs SA median | HD2 median 1-1.5 | dHD2 vs SA median | dPout2f vs SA")
    for n, p in enumerate(p1):
        lo, hi = (f >= 1e9) & (f <= 1.5e9), (f > 1.5e9) & (f <= 2e9)
        print(f"{p:+4g} | {np.nanmedian(P_in[n]):+6.1f} ({np.nanmin(P_in[n]):+.1f}..{np.nanmax(P_in[n]):+.1f}) | "
              f"{np.nanmedian(S21[n][lo]):6.2f} / {np.nanmedian(S21[n][hi]):6.2f} | "
              f"{rip(S21_raw[n][m12]):5.2f} -> {rip(S21[n][m12]):5.2f} | {np.nanmedian(dG[n]):+6.2f} ({np.isfinite(dG[n]).sum()}) | "
              f"{np.nanmedian(HD2[n][lo]):6.1f} | {np.nanmedian(dH[n]):+6.2f} ({np.isfinite(dH[n]).sum()}) | {np.nanmedian(dPo2[n]):+6.2f}")
    print(f"SA small-signal gain (de-embedded) 1-1.5 GHz: {np.round(sa_g0, 2)}")
    print("saved", png1, "\nsaved", png2, "\nsaved", csvp)


if __name__ == "__main__":
    main()
