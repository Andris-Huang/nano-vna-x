"""Block diagrams of the lumped_test_v0 measurement configurations -> data/lumped_test_v0/schematic.png/.svg"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "lumped_test_v0")
INK, MUTED = "#1f1f1d", "#6b6a65"
FILL = {"inst": "#e8eef8", "dut": "#ffe8cc", "pass": "#f1f0ec", "mix": "#e6f4ea", "cable": "#ffffff"}
EDGE = {"inst": "#2a78d6", "dut": "#e8590c", "pass": "#6b6a65", "mix": "#2f9e44", "cable": "#9a9892"}


def box(ax, x, y, text, kind="pass", w=1.25, h=0.62, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6 if kind in ("dut", "inst") else 1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if kind == "dut" else None)
    return (x, y, w, h)


def arrow(ax, a, b, label=None, dy=0.0, color=INK, style="-|>", ls="-"):
    (x0, y0, w0, h0), (x1, y1, w1, h1) = a, b
    if abs(y0 - y1) < 1e-6:
        p0, p1 = (x0 + w0 / 2, y0 + dy), (x1 - w1 / 2, y1 + dy)
    elif abs(x0 - x1) < 1e-6:
        s = 1 if y1 > y0 else -1
        p0, p1 = (x0, y0 + s * h0 / 2), (x1, y1 - s * h1 / 2)
    else:
        p0, p1 = (x0 + w0 / 2, y0), (x1 - w1 / 2, y1)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle=style, color=color, lw=1.2, ls=ls))
    if label:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.17, label, ha="center", fontsize=6.5, color=MUTED)


def chain(ax, y, items, title, note=None):
    ax.text(0.05, y + 0.62, title, fontsize=9.5, color=INK, weight="bold", ha="left")
    if note:
        ax.text(0.05, y - 0.62, note, fontsize=7, color=MUTED, ha="left", va="top")
    prev = None
    x = 0.8
    for text, kind, w in items:
        cur = box(ax, x + w / 2, y, text, kind, w=w)
        if prev:
            arrow(ax, prev, cur)
        prev = cur
        x += w + 0.38
    return prev


fig, ax = plt.subplots(figsize=(15, 13.5))
ax.set_xlim(0, 15); ax.set_ylim(0, 14.2); ax.axis("off")

# ---------------- B: lock-in heterodyne (main) ----------------
ax.text(0.05, 13.85, "B. Lock-in heterodyne S21 (dut_lockin_30dB = primary, dut_lockin_20dB = same with a 20 dB pad)",
        fontsize=10.5, weight="bold", color=INK)
y1, y2, y3 = 12.7, 11.2, 9.7
g12 = box(ax, 1.1, y1, "MXG .12\nRF = f\n+2..+10 dBm", "inst", w=1.35, h=0.85)
lc = box(ax, 2.85, y1, "long cable", "cable", w=1.1)
sp = box(ax, 4.45, y1, "4-way\nsplitter", "pass", w=1.0, h=0.85)
sc1 = box(ax, 6.05, y1, "short cable", "cable", w=1.15)
dut = box(ax, 7.75, y1, "DUT\n(amplifier)", "dut", w=1.3, h=0.85)
pad = box(ax, 9.45, y1, "30 dB pad\n(20 dB: older set)", "pass", w=1.45)
sc2 = box(ax, 11.15, y1, "short cable", "cable", w=1.15)
smx = box(ax, 12.9, y1, "signal mixer\nRF port", "mix", w=1.45, h=0.85)
for a_, b_ in [(g12, lc), (lc, sp), (sp, sc1), (sc1, dut), (dut, pad), (pad, sc2), (sc2, smx)]:
    arrow(ax, a_, b_)
ax.text(7.08, y1 + 0.62, "P_in(f)", fontsize=7, color=EDGE["dut"], ha="right")
ax.annotate("", xy=(7.08, y1 + 0.55), xytext=(0.45, y1 + 0.55), arrowprops=dict(arrowstyle="<->", color=EDGE["dut"], lw=0.9))
ax.text(3.6, y1 + 0.72, "de-embedded with FieldFox C (one measurement, includes splitter)", fontsize=6.8, color=EDGE["dut"], ha="center")
ax.annotate("", xy=(12.15, y1 - 0.55), xytext=(8.42, y1 - 0.55), arrowprops=dict(arrowstyle="<->", color=EDGE["dut"], lw=0.9))
ax.text(10.3, y1 - 0.75, "pad nominal + short cable (FieldFox E) + mixer G0(F) (receiver_mixer)", fontsize=6.8, color=EDGE["dut"], ha="center")

esg = box(ax, 9.45, y2, "ESG .10  LO+offset\nn·f + 25 kHz, +15 dBm\n(n = 1 fundamental, 2 = HD2)", "inst", w=2.2, h=0.9)
rmx = box(ax, 6.05, y2, "reference mixer", "mix", w=1.5)
ax.annotate("", xy=(rmx[0], y2 + 0.31), xytext=(sp[0], y1 - 0.43), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2,
            connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
ax.text(4.55, y2 + 0.6, "splitter out 2\n(RF copy = LO)", fontsize=6.5, color=MUTED, ha="left")
ax.annotate("", xy=(smx[0], y1 - 0.43), xytext=(esg[0] + 1.1, y2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2,
            connectionstyle="angle,angleA=0,angleB=-90,rad=0"))
ax.text(13.0, y2 + 0.15, "LO port", fontsize=6.5, color=MUTED)
ax.annotate("", xy=(rmx[0] + rmx[2] / 2, y2), xytext=(esg[0] - esg[2] / 2, y2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
ax.text(3.0, y2 - 0.05, "splitter outs 3, 4:\nunused (termination?)", fontsize=6.5, color=MUTED, ha="center")

lia = box(ax, 9.45, y3, "SR830 lock-in\nA in: R, θ    REF in", "inst", w=2.2, h=0.8)
ax.annotate("", xy=(lia[0] + 0.8, y3 + 0.4), xytext=(smx[0], y1 - 0.43 - 0.0), arrowprops=dict(arrowstyle="-", color="none"))
ax.plot([smx[0] + 0.55, smx[0] + 0.55, lia[0] + 1.1], [y1 - 0.43, y3, y3], color=INK, lw=1.2)
ax.annotate("", xy=(lia[0] + 1.1, y3), xytext=(lia[0] + 1.6, y3), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
ax.text(12.0, y3 + 0.12, "IF 25 kHz, long cable", fontsize=6.5, color=MUTED, ha="center")
ax.annotate("", xy=(lia[0] - 1.1, y3), xytext=(rmx[0], y2 - 0.31), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2,
            connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
ax.text(6.15, y3 + 0.12, "IF ref 25 kHz", fontsize=6.5, color=MUTED, ha="left")
ax.text(0.05, 8.95, "HD2 mode: the reference mixer mixes f with 2f+25 kHz (harmonic), the signal mixer mixes the DUT's 2f with 2f+25 kHz "
        "(fundamental). The signal-mixer LO (ESG) does not change with RF power.", fontsize=7, color=MUTED)

# ---------------- A: FieldFox SA ----------------
chain(ax, 7.8, [("ESG .10\nf, -10..+3 dBm", "inst", 1.5), ("short cable", "cable", 1.15), ("DUT\n(amplifier)", "dut", 1.3),
                ("long cable", "cable", 1.1), ("20 dB pad", "pass", 1.1), ("FieldFox N9918B\nSA: H1, H2, H3", "inst", 1.8)],
      "A. FieldFox SA harmonic test (dut_fieldfox_sa/amp_harm_full_203342)",
      "de-embedded: P_in = generator + short cable (E); P_out = SA + 20 dB + long cable (D)")
chain(ax, 6.0, [("MXG .12\nf, -10..+3 dBm", "inst", 1.5), ("cable", "cable", 0.9), ("FieldFox SA", "inst", 1.4)],
      "A'. Source harmonics of .12 (dut_fieldfox_sa/src12_harm_full_204852)")

# ---------------- C-F: FieldFox VNA components ----------------
ff1 = ("FieldFox\nport 1", "inst", 1.1)
ff2 = ("FieldFox\nport 2", "inst", 1.1)
chain(ax, 4.45, [ff1, ("long cable", "cable", 1.1), ("4-way splitter", "pass", 1.3), ("short cable", "cable", 1.15), ff2],
      "C. Input path (components_fieldfox/s21_longcable_splitter_shortcable_224652)")
chain(ax, 3.05, [ff1, ("long cable", "cable", 1.1), ff2], "D. Long cable (s21_longcable_225236)")
chain(ax, 1.65, [ff1, ("long cable", "cable", 1.1), ("attenuator\n(measures 10 dB)", "pass", 1.5), ff2],
      "F. Long cable + attenuator (s21_longcable_atten_225745)")
chain(ax, 0.35, [ff1, ("short cable", "cable", 1.15), ff2], "E. Short cable (s21_shortcable_1GHz_slices_190733, _190343)")
ax.text(8.2, 3.05, "VNA S21, 30 kHz-26.5 GHz, 1 GHz windows x 1001 pts,\n-15 dBm, IFBW 10 kHz, not de-embedded",
        fontsize=7.5, color=MUTED, va="center")
ax.text(8.2, 0.35, "Receiver: mixer conversion G0(F) from receiver_mixer/mixer_full_193158\n"
        "(RF .11, LO .10 at F + 25 kHz, IF on FieldFox SA, 50 ohm)", fontsize=7.5, color=MUTED, va="center")

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"schematic.{ext}"), dpi=130)
print("saved", os.path.join(OUT, "schematic.png"))
