"""Human-readable signal-flow diagram of the Nano_VNA_X board (X-parameter VNA), drawn in the style of
figure/bench.png with shaded functional blocks.

Connectivity was read from the PCB netlist (C:/Users/Public/Documents/Altium/Nano_VNA_X/PCB1.PcbDoc, 12/01/2026).
Output: figure/nano_vna_x_board.png and .svg
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "figure")
INK, GRAY = "#111111", "#4a4a4a"
LW = 2.5                      # line width in points
FS_BOX, FS_PART, FS_NOTE, FS_REGION = 13, 10.5, 10.5, 13.5

W, H, Y0 = 33.6, 19.6, 2.45
fig, ax = plt.subplots(figsize=(28, 28 * (H - Y0) / W))
ax.set_xlim(0, W); ax.set_ylim(Y0, H); ax.set_aspect("equal"); ax.axis("off")

# ---------------- functional regions (shaded) ----------------
REGIONS = [  # x0, x1, y0, y1, title, fill, title colour
    (0.2, 2.65, 5.6, 12.6, "Reference\nclock", "#ececec", "#444444"),
    (2.85, 14.75, 8.5, 18.4, "Source: stimulus f0 + phase reference", "#dceaf7", "#1f5f9e"),
    (2.85, 14.75, 3.0, 8.3, "LO: f0 + IF (fundamental) / SRD drive (harmonics)", "#ece2f6", "#6a3d9a"),
    (14.95, 25.05, 12.4, 18.4, "Test set: 2 ports, a/b-wave couplers", "#fde6d2", "#b35806"),
    (14.95, 25.05, 8.55, 12.25, "Rx_fundamental: heterodyne at f0", "#dcf1e0", "#2e7d32"),
    (14.95, 25.05, 5.05, 8.4, "Rx_harmonics: SRD harmonic mixing at n*f0", "#fff2c4", "#8a6d00"),
    (25.2, 33.4, 5.05, 18.4, "IF + digitizer: DUT / REF / PWR", "#e4e8ef", "#37474f"),
]
for x0, x1, y0, y1, title, fill, tc in REGIONS:
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=fill, ec="none", zorder=0))
    bottom = title.startswith("Rx_harm")
    ax.text(x0 + 0.18, y0 + 0.15 if bottom else y1 - 0.15, title, va="bottom" if bottom else "top", ha="left", fontsize=FS_REGION, color=tc, weight="bold", zorder=5)


def box(x, y, text, part=None, w=1.6, h=0.8, dashed=False, part_pos="above", fs=FS_BOX):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=INK, lw=LW, ls="--" if dashed else "-",
                           zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4)
    if part:
        if part_pos == "above":
            ax.text(x, y + h / 2 + 0.1, part, ha="center", va="bottom", fontsize=FS_PART, color=GRAY, zorder=4)
        elif part_pos == "below":
            ax.text(x, y - h / 2 - 0.1, part, ha="center", va="top", fontsize=FS_PART, color=GRAY, zorder=4)
        elif part_pos == "right":
            ax.text(x + w / 2 + 0.12, y, part, ha="left", va="center", fontsize=FS_PART, color=GRAY, zorder=4)
        elif part_pos == "left":
            ax.text(x - w / 2 - 0.12, y, part, ha="right", va="center", fontsize=FS_PART, color=GRAY, zorder=4)


def mixer(x, y, label=None, r=0.45, pos="above-left"):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=LW, zorder=3))
    d = r * 0.707
    ax.plot([x - d, x + d], [y - d, y + d], color=INK, lw=LW, zorder=4)
    ax.plot([x - d, x + d], [y + d, y - d], color=INK, lw=LW, zorder=4)
    if label and pos == "above-left":
        ax.text(x - r - 0.08, y + r + 0.02, label, ha="right", va="bottom", fontsize=FS_PART, color=GRAY, zorder=4)
    elif label:  # below-right
        ax.text(x + r + 0.1, y - 0.3, label, ha="left", va="top", fontsize=FS_PART, color=GRAY, zorder=4)


def amp(x, y, text, part=None, w=1.1, h=0.95):
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x - w / 2, y + h / 2), (x + w / 2, y)], closed=True,
                         fc="white", ec=INK, lw=LW, zorder=3))
    ax.text(x - w / 6, y, text, ha="center", va="center", fontsize=FS_PART, color=INK, zorder=4)
    if part:
        ax.text(x, y + h / 2 + 0.1, part, ha="center", va="bottom", fontsize=FS_PART, color=GRAY, zorder=4)


def wire(*pts, arrow=True, dashed=False):
    xs, ys = zip(*pts)
    ls = "--" if dashed else "-"
    if arrow:
        ax.plot(xs[:-1], ys[:-1], color=INK, lw=LW, ls=ls, zorder=2, solid_capstyle="butt")
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=LW, ls=ls, shrinkA=0, shrinkB=0,
                                    mutation_scale=16))
    else:
        ax.plot(xs, ys, color=INK, lw=LW, ls=ls, zorder=2)


def dot(x, y):
    ax.add_patch(Circle((x, y), 0.1, color=INK, zorder=4))


def note(x, y, s, ha="left", va="bottom", size=FS_NOTE, color=GRAY):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, zorder=4)


ax.text(0.2, H - 0.2, "Nano_VNA_X: X-parameter VNA board, signal flow", fontsize=20, color=INK, va="top",
        weight="bold")
note(0.2, H - 0.85, "Measures the a/b waves at f0 and its harmonics n*f0. The REF channel gives the phase reference at "
     "each harmonic. Grey text gives part numbers. From the PCB1.PcbDoc netlist (12/01/2026).", va="top", size=12)

# ---------------- reference clock ----------------
ax.add_patch(Circle((1.4, 10.6), 0.55, fc="white", ec=INK, lw=LW, zorder=3))
ax.text(1.4, 10.6, "~", ha="center", va="center", fontsize=26, color=INK, zorder=4)
note(1.4, 9.95, "100 MHz XO", ha="center", va="top", size=FS_BOX, color=INK)
note(1.4, 9.5, "CWX813", ha="center", va="top")
wire((1.4, 9.05), (1.4, 8.15))
box(1.4, 7.7, "Clock\nbuffer", "PL133-27", w=1.8, h=0.9, part_pos="below")
note(1.4, 6.6, "ADC clocks (x3)\nREF OUT J5, J6", ha="center", va="top")
wire((1.95, 10.6), (2.75, 10.6), arrow=False)
wire((2.75, 6.8), (2.75, 14.6), arrow=False)
dot(2.75, 10.6)
wire((2.75, 14.6), (3.05, 14.6))
wire((2.75, 6.8), (3.05, 6.8))

# ---------------- source: stimulus (OUT A) and phase reference (OUT B) ----------------
box(4.0, 14.6, "Source\nPLL\n\nLMX2592", None, w=1.9, h=3.4)
yA, yB = 15.9, 13.3
note(4.05, yA + 0.1, "OUT A", ha="left"); note(4.05, yB + 0.1, "OUT B", ha="left")
wire((4.95, yA), (5.6, yA))
box(6.4, yA, "Filter", "BPGE-252R+")
wire((7.2, yA), (7.7, yA))
box(8.5, yA, "0 / 7 dB", "PE42521 x2, YAT-7A+")
wire((9.3, yA), (9.8, yA))
box(10.6, yA, "Splitter", "EP2C+")
wire((11.4, yA), (15.4, yA))
note(12.2, yA + 0.1, "stimulus")

wire((4.95, yB), (5.6, yB))
box(6.4, yB, "Filter", "BPGE-252R+")
wire((7.2, yB), (7.7, yB))
box(8.5, yB, "7 dB", "YAT-7A+")
wire((9.3, yB), (10.05, yB))
amp(10.6, yB, "Amp", "ADL5611")
wire((11.15, yB), (11.95, yB))
box(12.8, yB, "Filter", "BFCN-2435+", w=1.7)
wire((12.8, yB - 0.4), (12.8, 11.1))
note(12.9, 12.0, "PH_REF")
box(12.8, 10.6, "Het/Harm\nselect", "PE42521", w=1.9, h=1.0, part_pos="left")

# splitter's second output -> power detector (top lane)
wire((10.6, yA + 0.4), (10.6, 17.45), (25.65, 17.45))
note(12.2, 17.55, "incident-power sample")

# ---------------- test set ----------------
box(16.2, yA, "Port SW", "PE42521")
wire((17.0, yA), (17.3, yA), (17.3, 16.6), (17.95, 16.6))
wire((17.3, yA), (17.3, 14.4), (19.45, 14.4))
dot(17.3, yA)
box(18.9, 16.6, "Fwd coupler", None, w=1.9)
note(19.05, 16.1, "MACP-011088", va="top")
box(20.4, 14.4, "Rev coupler", "MACP-011088", w=1.9)
wire((19.85, 16.6), (21.9, 16.6))
wire((21.35, 14.4), (21.9, 14.4))
box(22.6, 16.6, "PORT 1", "FDUT", w=1.4, part_pos="below")
box(22.6, 14.4, "PORT 2", "RDUT", w=1.4, part_pos="below")
wire((23.3, 16.6), (24.2, 16.6), (24.2, 15.9), arrow=False, dashed=True)
wire((23.3, 14.4), (24.2, 14.4), (24.2, 15.1), arrow=False, dashed=True)
box(24.2, 15.5, "DUT", None, w=1.1, h=0.8, dashed=True)
# coupled ports -> receiver select
wire((18.9, 16.2), (18.9, 13.55))
wire((20.4, 14.0), (20.4, 13.55))
note(19.0, 13.75, "b/a (F)", ha="left"); note(20.5, 13.6, "b/a (R)", ha="left")
box(19.65, 13.1, "Het/Harm select (F, R)", "PE42521 x2", w=2.6, h=0.9, fs=11.5, part_pos="right")

# ---------------- Rx_fundamental ----------------
wire((19.65, 12.65), (19.65, 11.8))
box(19.65, 11.4, "F/R SW", "PE42521", w=1.7, part_pos="left")
wire((20.5, 11.4), (21.85, 11.4))
mixer(22.3, 11.4, "DUT mixer\nSIM83LH+", pos="below-right")
# REF heterodyne path
wire((13.75, 10.85), (14.6, 10.85), (14.6, 9.6), (21.85, 9.6))
note(15.6, 9.7, "14 dB pad")
mixer(22.3, 9.6, "REF mixer\nSIM83LH+", pos="below-right")

# ---------------- Rx_harmonics ----------------
wire((18.35, 13.1), (17.0, 13.1), (17.0, 8.0))
box(17.0, 7.6, "F/R SW", "PE42521", w=1.6, part_pos="below")
wire((17.8, 7.6), (21.85, 7.6))
mixer(22.3, 7.6, "DUT SRD mixer  MSPD1012")
wire((13.75, 10.35), (14.2, 10.35), (14.2, 5.8), (21.85, 5.8))
note(15.6, 5.9, "14 dB pad")
mixer(22.3, 5.8, "REF SRD mixer  MSPD1012")

# ---------------- LO ----------------
yL = 6.8
box(4.0, yL, "Offset PLL\nLMX2592", None, w=1.9, h=1.2)
wire((4.95, yL), (5.6, yL))
box(6.4, yL, "7 dB", "YAT-7A+")
wire((7.2, yL), (7.95, yL))
amp(8.5, yL, "LNA", "PMA3-83LN+")
wire((9.05, yL), (9.8, yL))
box(10.6, yL, "Het/Harm\nSW", "PE42521", h=0.9)
# heterodyne LO: splitter -> both SIM83LH+ (LO port from below)
wire((11.4, 7.0), (11.75, 7.0), (11.75, 7.45), (12.15, 7.45))
box(12.9, 7.45, "Splitter", "EP2C+", w=1.5, h=0.7)
wire((13.65, 7.6), (15.2, 7.6), (15.2, 10.6), (22.3, 10.6), (22.3, 10.95))
wire((13.65, 7.3), (15.6, 7.3), (15.6, 8.85), (22.3, 8.85), (22.3, 9.15))
# harmonic LO: splitter -> per-mixer 14 dB / ADL5611 / balun -> SRD mixers (LO from below)
wire((10.6, yL - 0.45), (10.6, 4.95))
box(10.6, 4.6, "Splitter", "EP2C+", w=1.5, h=0.7, part_pos="left")
wire((11.35, 4.6), (11.8, 4.6))
box(13.1, 4.6, "14 dB > Amp > Balun", None, w=2.6, h=0.9, fs=11.5)
note(13.1, 4.05, "x2 (one per SRD mixer)\nYAT-7A+ x2, ADL5611, TC1-1-13M+", ha="center", va="top")
wire((14.4, 4.75), (23.3, 4.75), (23.3, 6.75), (22.3, 6.75), (22.3, 7.15))
wire((14.4, 4.45), (22.3, 4.45), (22.3, 5.35))

# ---------------- IF + digitizer ----------------
# DUT IF: SIM83LH+ (11.4) + SRD (7.6);  REF IF: SIM83LH+ (9.6) + SRD (5.8)
wire((22.75, 11.4), (24.8, 11.4), (24.8, 10.85), (25.65, 10.85))
wire((22.75, 7.6), (24.0, 7.6), (24.0, 10.35), (25.65, 10.35))
wire((22.75, 9.6), (24.4, 9.6), (24.4, 6.85), (25.65, 6.85))
wire((22.75, 5.8), (24.8, 5.8), (24.8, 6.35), (25.65, 6.35))
for y, name in [(10.6, "DUT[7:0]"), (6.6, "REF[7:0]")]:
    box(26.4, y, "IF SW", "TS5A3159", w=1.5, h=0.9)
    wire((27.15, y), (27.85, y))
    box(28.6, y, "IF filter", "LTC1562", w=1.5, h=0.9)
    wire((29.35, y), (30.05, y))
    box(30.8, y, "ADC", "ADC08100", w=1.5, h=0.9)
    wire((31.55, y), (32.05, y))
    note(32.1, y, name, va="center", size=FS_PART, color=INK)
box(26.4, 17.45, "Detector", "ADL5903", w=1.5, h=0.75, part_pos="below")
wire((27.15, 17.45), (30.05, 17.45))
box(30.8, 17.45, "ADC", "ADC08100", w=1.5, h=0.75, part_pos="below")
wire((31.55, 17.45), (32.05, 17.45))
note(32.1, 17.45, "PWR[7:0]", va="center", size=FS_PART, color=INK)
note(25.4, 4.85, "8-bit buses go to 0.1 in headers\n(DUT, REF, PWR)", va="top")

# ---------------- control ----------------
note(0.2, Y0 + 0.1,
     "Control headers:  TOP1 / TOP2 = SPI for the two PLLs;  TOP3 = port switch and 0/7 dB select;  "
     "ReceiverCTRL = HARMSEL (het/harm), RSEL (F/R), ADC control.  Coupler 4th ports have 50 ohm loads.",
     va="bottom", size=11)

fig.subplots_adjust(0, 0, 1, 1)
os.makedirs(OUT, exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"nano_vna_x_board.{ext}"), dpi=110, facecolor="white")
print("saved", os.path.join(OUT, "nano_vna_x_board.png"))
