"""Block diagram of the bench after the 12/09/2026 rewiring (bench_v3 hardware), in the style of bench_v2.png.

    RF:  N5181A .12 (0..+6 dBm) -> ZFRSC-42-S+ -> [P1] LNA -> board RF comb (BPF+SRD) -> board Mixer A
                                               [P2] ZFRSC-42-S+ -> ZX47-40-S+ detector -> CH3, and -> DUT port 1
         DUT port 2 -> board Mixer B
    LO:  E4438C .10 (+10 dBm, f_RF - 20 MHz) -> ZC4PD-153-S+ 4-way: P1 -> board LO comb 1 -> Mixer A,
         P2 -> board LO comb 2 -> Mixer B, P3/P4 -> 50 ohm
    IF:  Mixer A -> CH1 (phase reference), Mixer B -> CH2 (DUT), IF_n = n * 20 MHz

Output: figure/bench_v3.png and .svg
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

fig, ax = plt.subplots(figsize=(18, 10.0))
ax.set_xlim(0, 26.2); ax.set_ylim(-0.6, 14.2); ax.set_aspect("equal"); ax.axis("off")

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
Y_L1, Y_L2 = Y_LO + 1.75, Y_LO - 1.75          # on-board LO combs
X_SRC, X_SPL2, X_LNA = 1.5, 4.2, 7.4
X_SPLB, X_DUT = 5.7, 8.9                       # 2nd splitter (detector / DUT), DUT
X_LOSRC, X_SPL4 = 5.9, 9.0                     # LO source, 4-way splitter (centre)
X_BRD0, X_BRD1 = 11.3, 19.2                    # board outline
X_RFC, X_LOC, X_MIX, X_SCOPE = 13.0, 15.4, 18.5, 23.2

# ---------------- board outline ----------------
ax.add_patch(FancyBboxPatch((X_BRD0, Y_DUT - 1.35), X_BRD1 - X_BRD0, (Y_REF + 1.05) - (Y_DUT - 1.35),
                            boxstyle="round,pad=0,rounding_size=0.25", fc="#fbf7ef", ec="#9a7b4f",
                            lw=1.6, ls=(0, (6, 4)), zorder=1))
ax.text(X_BRD0 + 0.2, Y_DUT - 1.12, "custom board: RF comb, two LO combs, two mixers", fontsize=9,
        color="#7a5c32", weight="bold", zorder=5)

# ---------------- RF source + 2-way splitter ----------------
box(X_SRC, Y_REF, "N5181A  (RF)", "169.254.1.12", fc="#dceaf7")
label(0.35, Y_REF + 0.8, "f_RF = 2.4–2.5 GHz\nP_RF = 0 … +6 dBm", color=C_RF)
box(X_SPL2, Y_REF, "Splitter", "ZFRSC-42-S+", w=1.9, fc="#f3f3f3")
wire([(X_SRC + BW / 2, Y_REF), (X_SPL2 - 0.95, Y_REF)], C_RF)

# reference RF chain (top row)
wire([(X_SPL2 + 0.95, Y_REF), (X_LNA - BW / 2, Y_REF)], C_RF)
label(X_SPL2 + 1.0, Y_REF + 0.18, "P1", fontsize=8)
box(X_LNA, Y_REF, "LNA", "ZX60-123LN-S+", fc="#fff2c4")
wire([(X_LNA + BW / 2, Y_REF), (X_RFC - 1.3, Y_REF)], C_RF)
box(X_RFC, Y_REF, "RF comb", "BPF + SRD", w=2.6, fc="#fde6d2")
wire([(X_RFC + 1.3, Y_REF), (X_MIX - 0.42, Y_REF)], C_RF)
label(X_RFC + 1.45, Y_REF + 0.18, "comb  n·f_RF", color=C_RF)
mixer(X_MIX, Y_REF)
label(X_MIX - 0.75, Y_REF + 0.55, "RF", fontsize=8)
label(X_MIX - 2.7, Y_REF - 0.95, "Mixer A (REF)", color=INK, weight="bold")

# DUT path (bottom row)
wire([(X_SPL2, Y_REF - BH / 2), (X_SPL2, Y_DUT), (X_SPLB - 0.95, Y_DUT)], C_RF)
label(X_SPL2 + 0.12, Y_REF - 0.95, "P2", fontsize=8)
box(X_SPLB, Y_DUT, "Splitter", "ZFRSC-42-S+", w=1.9, fc="#f3f3f3")
wire([(X_SPLB + 0.95, Y_DUT), (X_DUT - 1.1, Y_DUT)], C_RF)
label(X_SPLB + 1.1, Y_DUT + 0.2, "a1", color=C_RF)
wire([(X_SPLB, Y_DUT - BH / 2), (X_SPLB, Y_DET + BH / 2)], C_RF)
box(X_SPLB, Y_DET, "Power detector", "ZX47-40-S+", w=2.9, fc="#fff2c4")
box(X_DUT, Y_DUT, "DUT", "", w=2.2, fc="#e4e8ef")
label(X_DUT - 1.1, Y_DUT - 0.85, "port 1", fontsize=8)
label(X_DUT + 0.35, Y_DUT - 0.85, "port 2", fontsize=8)
wire([(X_DUT + 1.1, Y_DUT), (X_MIX - 0.42, Y_DUT)], C_RF)
label(X_BRD0 + 0.25, Y_DUT + 0.18, "b2: n·f_RF (DUT harmonics)", color=C_RF)
mixer(X_MIX, Y_DUT)
label(X_MIX - 0.75, Y_DUT - 0.7, "RF", fontsize=8)
label(X_MIX - 2.7, Y_DUT - 0.75, "Mixer B (DUT)", color=INK, weight="bold")

# ---------------- LO source -> 4-way splitter -> two board LO combs ----------------
box(X_LOSRC, Y_LO, "E4438C  (LO)", "169.254.1.10", fc="#ece2f6")
label(X_LOSRC - 1.1, Y_LO - 2.75, "harmonic mixing: f_LO = f_RF − 20 MHz\nheterodyne: f_LO = n·f_RF − 20 MHz\nP_LO = +10 dBm (max +16)", color=C_LO)
SPL4_W, SPL4_H = 1.9, 3.0
box(X_SPL4, Y_LO, "", "", w=SPL4_W, h=SPL4_H, fc="#f3f3f3")
ax.text(X_SPL4, Y_LO + 0.2, "4-way\nsplitter", ha="center", va="center", fontsize=10, weight="bold", zorder=4)
ax.text(X_SPL4 - 0.05, Y_LO - 0.75, "ZC4PD-153-S+", ha="center", fontsize=7.5, color=GRAY, zorder=4)
wire([(X_LOSRC + BW / 2, Y_LO), (X_SPL4 - SPL4_W / 2, Y_LO)], C_LO)
xr = X_SPL4 + SPL4_W / 2
P = {1: Y_LO + 1.1, 3: Y_LO + 0.37, 4: Y_LO - 0.37, 2: Y_LO - 1.1}
for k, y in P.items():
    ax.text(xr - 0.1, y, str(k), ha="right", va="center", fontsize=8, color=GRAY, zorder=4)
for k in (3, 4):
    ax.plot([xr, xr + 0.15], [P[k]] * 2, color=INK, lw=1.4)
    term50(xr + 0.15, P[k])
XJ = X_BRD0 - 0.45                              # vertical run just outside the board
wire([(xr, P[1]), (XJ, P[1]), (XJ, Y_L1), (X_LOC - 1.2, Y_L1)], C_LO)
wire([(xr, P[2]), (XJ, P[2]), (XJ, Y_L2), (X_LOC - 1.2, Y_L2)], C_LO)
for yy in (Y_L1, Y_L2):
    label(XJ + 0.95, yy + 0.18, "≈ +9 dBm", color=C_LO, fontsize=8)
box(X_LOC, Y_L1, "LO comb 1", "BPF + SRD", w=2.4, fc="#fde6d2")
box(X_LOC, Y_L2, "LO comb 2", "BPF + SRD", w=2.4, fc="#fde6d2")
wire([(X_LOC + 1.2, Y_L1), (X_MIX, Y_L1), (X_MIX, Y_REF - 0.42)], C_LO)
wire([(X_LOC + 1.2, Y_L2), (X_MIX, Y_L2), (X_MIX, Y_DUT + 0.42)], C_LO)
label(X_LOC + 1.3, Y_L1 + 0.18, "n·f_LO", color=C_LO)
label(X_LOC + 1.3, Y_L2 + 0.18, "n·f_LO", color=C_LO)
label(X_MIX + 0.12, (Y_L1 + Y_REF) / 2, "LO", fontsize=8)
label(X_MIX + 0.12, (Y_L2 + Y_DUT) / 2, "LO", fontsize=8)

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
label(X_BRD1 + 0.15, Y_REF + 0.2, "IF  n·20 MHz", color=C_IF)
label(X_BRD1 + 0.15, Y_DUT + 0.2, "IF  n·20 MHz", color=C_IF)
label(X_BRD1 + 0.15, Y_REF - 0.45, "(phase ref)", color=C_IF)
label(X_BRD1 + 0.15, Y_DUT - 0.45, "(DUT)", color=C_IF)

ax.text(0.3, 13.85, "bench_v3 hardware  (rewired 12/09/2026)", fontsize=14, weight="bold")
ax.text(0.3, 12.95, "RF and LO sources swapped; LO drives two on-board LO combs (one per mixer) with no LNA.\n"
        "IF: harmonic mixing n·20 MHz (one capture), heterodyne 20 MHz per harmonic (n = 1, 2).   phase_n = ∠CH2_n − ∠CH1_n,   amp_n = P(CH2_n) − P_det(CH3)",
        fontsize=9.5, color=GRAY)

os.makedirs(OUT, exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"bench_v3.{ext}"), dpi=150, bbox_inches="tight")
print("saved", os.path.join(OUT, "bench_v3.png"))
