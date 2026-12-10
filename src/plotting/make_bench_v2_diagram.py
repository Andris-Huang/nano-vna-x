"""Block diagram of bench_v2 (12/08/2026): SRD-comb harmonic receiver with a reference and a DUT mixer
read on the scope. Drawn in the style of figure/bench.png.

Output: figure/bench_v2.png and .svg
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "figure")
INK, GRAY = "#111111", "#555555"
LW = 1.8
C_RF, C_LO, C_IF = "#1f5f9e", "#6a3d9a", "#2e7d32"

fig, ax = plt.subplots(figsize=(17, 10.0))
ax.set_xlim(0, 25); ax.set_ylim(-0.5, 14.2); ax.set_aspect("equal"); ax.axis("off")

BW, BH = 2.2, 1.1      # default block size


def box(x, y, title, sub="", w=BW, h=BH, fc="white", ec=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=LW, zorder=3))
    ax.text(x, y + (0.13 if sub else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", zorder=4)
    if sub:
        ax.text(x, y - 0.25, sub, ha="center", va="center", fontsize=8.3, color=GRAY, zorder=4)


def mixer(x, y, r=0.42):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=LW, zorder=3))
    d = r * 0.707
    ax.plot([x - d, x + d], [y - d, y + d], color=INK, lw=LW, zorder=4)
    ax.plot([x - d, x + d], [y + d, y - d], color=INK, lw=LW, zorder=4)


def wire(pts, color=INK, arrow=True):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=LW, zorder=2, solid_capstyle="round")
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=LW, mutation_scale=16), zorder=2)


def label(x, y, s, color=GRAY, fontsize=8.8, **kw):
    ax.text(x, y, s, fontsize=fontsize, color=color, zorder=5, **kw)


def term50(x, y):
    """50-ohm termination: resistor box to ground."""
    ax.add_patch(Rectangle((x, y - 0.13), 0.55, 0.26, fc="white", ec=INK, lw=1.4, zorder=3))
    ax.plot([x + 0.55, x + 0.75], [y, y], color=INK, lw=1.4)
    for i, w in enumerate((0.24, 0.16, 0.08)):
        ax.plot([x + 0.75 + 0.07 * i] * 2, [y - w, y + w], color=INK, lw=1.4)
    label(x + 0.05, y + 0.2, "50 Ω", fontsize=7.5)


Y_REF, Y_LO, Y_DUT, Y_DET = 11.6, 7.3, 2.9, 0.5
X_SPLB = 7.6       # 2nd ZFRSC-42-S+ (DUT / detector)
X_SPL2, X_LNA, X_SRD, X_SPL4, X_MIX, X_SCOPE = 4.2, 8.6, 11.6, 14.6, 18.4, 22.4

# ---------------- RF source + 2-way splitter ----------------
box(1.5, Y_REF, "E4438C  (RF)", "169.254.1.10", fc="#dceaf7")
label(0.35, Y_REF + 0.8, "f_RF = 2.4–2.5 GHz\nP_RF = −13…−3 dBm", color=C_RF)
box(X_SPL2, Y_REF, "Splitter", "ZFRSC-42-S+", w=1.9, fc="#f3f3f3")
wire([(2.6, Y_REF), (X_SPL2 - 0.95, Y_REF)], C_RF)

# reference RF chain (top row)
wire([(X_SPL2 + 0.95, Y_REF), (X_LNA - BW / 2, Y_REF)], C_RF)
box(X_LNA, Y_REF, "LNA", "ZX60-123LN-S+", fc="#fff2c4")
wire([(X_LNA + BW / 2, Y_REF), (X_SRD - BW / 2 - 0.2, Y_REF)], C_RF)
box(X_SRD, Y_REF, "BPF + SRD", "custom board", w=2.6, fc="#fde6d2")
wire([(X_SRD + 1.3, Y_REF), (X_MIX - 0.42, Y_REF)], C_RF)
label(X_SRD + 1.45, Y_REF + 0.18, "comb  n·f_RF", color=C_RF)
mixer(X_MIX, Y_REF)
label(X_MIX - 0.75, Y_REF + 0.55, "RF", fontsize=8)
label(X_MIX - 0.25, Y_REF + 0.62, "Mixer A (REF)\nZX05-43-S+", color=INK, weight="bold")

# DUT path (bottom row)
wire([(X_SPL2, Y_REF - BH / 2), (X_SPL2, Y_DUT), (X_SPLB - 0.95, Y_DUT)], C_RF)
label(X_SPL2 + 0.15, Y_DUT + 0.2, "f_RF", color=C_RF)
box(X_SPLB, Y_DUT, "Splitter", "ZFRSC-42-S+", w=1.9, fc="#f3f3f3")
wire([(X_SPLB + 0.95, Y_DUT), (X_SRD - 1.3, Y_DUT)], C_RF)
label(X_SPLB + 1.05, Y_DUT + 0.2, "a1: f_RF", color=C_RF)
# power detector -> CH3 (incident-power reference)
wire([(X_SPLB, Y_DUT - BH / 2), (X_SPLB, Y_DET + BH / 2)], C_RF)
box(X_SPLB, Y_DET, "Power detector", "ZX47-40-S+", w=2.9, fc="#fff2c4")
box(X_SRD, Y_DUT, "DUT", "", w=2.6, fc="#e4e8ef")
label(X_SRD - 1.25, Y_DUT - 0.85, "port 1", fontsize=8)
label(X_SRD + 0.65, Y_DUT - 0.85, "port 2", fontsize=8)
wire([(X_SRD + 1.3, Y_DUT), (X_MIX - 0.42, Y_DUT)], C_RF)
label(X_SRD + 1.45, Y_DUT + 0.18, "b2: n·f_RF (DUT harmonics)", color=C_RF)
mixer(X_MIX, Y_DUT)
label(X_MIX - 0.75, Y_DUT - 0.7, "RF", fontsize=8)
label(X_MIX - 0.25, Y_DUT - 1.2, "Mixer B (DUT)\nZX05-43-S+", color=INK, weight="bold")

# ---------------- LO source chain (middle row) ----------------
box(1.5 + 4.4, Y_LO, "N5181A  (LO)", "169.254.1.12", fc="#ece2f6")
label(4.75, Y_LO + 0.75, "f_LO = f_RF − 20 MHz\nP_LO = −3 dBm", color=C_LO)
wire([(5.9 + BW / 2, Y_LO), (X_LNA + 0.75 - BW / 2, Y_LO)], C_LO)
box(X_LNA + 0.75, Y_LO, "LNA", "ZX60-123LN-S+", fc="#fff2c4")
box(X_SRD + 0.65, Y_LO, "BPF + SRD", "same board type", w=2.4, fc="#fde6d2")
# (the LNA box is shifted right so the LO row clears the source label)
wire([(X_LNA + 0.75 + BW / 2, Y_LO), (X_SRD + 0.65 - 1.2, Y_LO)], C_LO)
SPL4_H = 3.0
box(X_SPL4 + 0.9, Y_LO, "", "", w=1.9, h=SPL4_H, fc="#f3f3f3")
ax.text(X_SPL4 + 0.9, Y_LO + 0.2, "4-way\nsplitter", ha="center", va="center", fontsize=10, weight="bold", zorder=4)
ax.text(X_SPL4 + 0.85, Y_LO - 0.75, "ZC4PD-153-S+", ha="center", fontsize=7.5, color=GRAY, zorder=4)
wire([(X_SRD + 0.65 + 1.2, Y_LO), (X_SPL4 - 0.05, Y_LO)], C_LO)
label(X_SRD + 1.9, Y_LO + 0.18, "n·f_LO", color=C_LO)
xr = X_SPL4 + 1.85
P = {1: Y_LO + 1.1, 2: Y_LO + 0.37, 3: Y_LO - 0.37, 4: Y_LO - 1.1}
for k, y in P.items():
    ax.text(xr - 0.1, y, str(k), ha="right", va="center", fontsize=8, color=GRAY, zorder=4)
term50(xr + 0.15, P[2]); ax.plot([xr, xr + 0.15], [P[2]] * 2, color=INK, lw=1.4)
term50(xr + 0.15, P[3]); ax.plot([xr, xr + 0.15], [P[3]] * 2, color=INK, lw=1.4)
wire([(xr, P[1]), (X_MIX, P[1]), (X_MIX, Y_REF - 0.42)], C_LO)
wire([(xr, P[4]), (X_MIX, P[4]), (X_MIX, Y_DUT + 0.42)], C_LO)
label(X_MIX + 0.12, (P[1] + Y_REF) / 2 - 0.4, "LO", fontsize=8)
label(X_MIX + 0.12, (P[4] + Y_DUT) / 2 + 0.2, "LO", fontsize=8)

# ---------------- scope ----------------
_top, _bot = Y_REF + 0.8, Y_DET - 0.7
box(X_SCOPE + 0.6, (_top + _bot) / 2, "", "", w=2.6, h=_top - _bot, fc="#dcf1e0")
ax.text(X_SCOPE + 0.6, Y_LO + 0.3, "Scope\nDSO5014A", ha="center", va="center", fontsize=11, weight="bold", zorder=4)
ax.text(X_SCOPE + 0.6, Y_LO - 0.7, "169.254.254.254\n100 MHz BW", ha="center", va="center", fontsize=8.3,
        color=GRAY, zorder=4)
wire([(X_MIX + 0.42, Y_REF), (X_SCOPE - 0.7, Y_REF)], C_IF)
wire([(X_MIX + 0.42, Y_DUT), (X_SCOPE - 0.7, Y_DUT)], C_IF)
ax.text(X_SCOPE - 0.6, Y_REF, "CH1", ha="left", va="center", fontsize=9, weight="bold", zorder=4)
ax.text(X_SCOPE - 0.6, Y_DUT, "CH2", ha="left", va="center", fontsize=9, weight="bold", zorder=4)
wire([(X_SPLB + 1.45, Y_DET), (X_SCOPE - 0.7, Y_DET)], C_IF)
ax.text(X_SCOPE - 0.6, Y_DET, "CH3", ha="left", va="center", fontsize=9, weight="bold", zorder=4)
label(X_SPLB + 1.6, Y_DET + 0.2, "DC  V_det  →  P_det = A(f) − 40·V   (A ≈ 39.9 dBm @ 2.45 GHz)", color=C_IF)
label(X_SCOPE - 0.6, Y_DET - 0.42, "1 MΩ", fontsize=7.5)
label(X_MIX + 0.55, Y_REF + 0.2, "IF  n·20 MHz", color=C_IF)
label(X_MIX + 0.55, Y_DUT + 0.2, "IF  n·20 MHz", color=C_IF)
label(X_MIX + 0.6, Y_REF - 0.45, "(phase ref)", color=C_IF)
label(X_MIX + 0.6, Y_DUT - 0.45, "(DUT)", color=C_IF)

ax.text(0.3, 13.85, "bench_v2  (12/08/2026)", fontsize=14, weight="bold")
ax.text(0.3, 13.25, "Harmonic n:  IF_n = n·(f_RF − f_LO) = n·20 MHz.   "
        "phase_n = ∠CH2_n − ∠CH1_n,   amp_n = P(CH2_n) − P_det(CH3)   (a thru calibrates both)",
        fontsize=9.5, color=GRAY)

os.makedirs(OUT, exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"bench_v2.{ext}"), dpi=150, bbox_inches="tight")
print("saved", os.path.join(OUT, "bench_v2.png"))
