"""bench_v3 GUI (Qt / PySide6, "edes" theme): bench_v2 scan + per-point waveform/spectrum views + live (CW) mode.

    python test_codes/bench_v3_gui.py              # real instruments (E4438C .10, N5181A .12, DSO5014A)
    python test_codes/bench_v3_gui.py --demo       # simulated bench, no instruments touched
    python test_codes/bench_v3_gui.py --load data/<date>/bench_v3/dut_123456.npz   (bench_v2 .npz also opens)

Left: Scan tab (same settings as bench_v2 + waveform saving) and Live tab (f_RF, IF offset, P_RF, P_LO,
harmonics, averages, settle, refresh, RF/LO on, auto V/div; Enter or Apply sends changes while running).
View box: harmonic, P_RF and f_RF to show, FFT window, phase mask (bold vs faint phase bins), time window.
Top: P_det readout. Tabs: DUT (CH2), Reference (CH1), Harmonic vs f (live: vs time), Raw FFT, Maps.

Waveform saving: "all points" writes every raw record to <base>_wave.h5. After a scan that saved all
points finishes, the selector moves to "key data only" for the next scan (the user's 12/09 request).

Style: the user's "edes" palette (navy #1A365D, gold #D4AF37, background #E6EEF4, ...) on Qt Fusion, after
their edes dashboard apply_theme(). The earlier Tk version is test_codes/bench_v3_gui_tk.py.
"""
GUI_VERSION = "3.2"
# 3.0  12/09  Qt/edes GUI, detection-method selector (harmonic mixing / heterodyne), sweep progress bar
# 3.1  12/10  FFT phase shown at every bin (masked bins faint), P_LO default +10 dBm
# 3.2  12/10  scope CH1/CH2 forced to 50 ohm, 0 V offset at the start of every scan and live run
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, os, queue, sys, threading, time, traceback

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6 import QtCore, QtGui, QtWidgets as W
from PySide6.QtCore import Qt

import bench_v2_scan as S
import bench_v3_scan as V
import plot_bench_v3 as PV

# ------------------------------------------------------------------------------------- theme ---
NAVY, NAVY_HOVER, NAVY_PRESSED = "#1A365D", "#2A4D7C", "#0F233F"
GOLD, BG, BORDER, LIGHT, LIGHT_HOVER = "#D4AF37", "#E6EEF4", "#8FA8C1", "#CBD5E1", "#B4C6D8"
VIEW, ALT, DISABLED_TEXT = "#F8FAFC", "#EEF3F8", "#64748B"

EDES_QSS = f"""
QWidget {{ background: {BG}; color: #000; font-size: 11pt; }}
QLabel {{ background: transparent; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 14px; padding: 10px 6px 6px 6px;
            font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top center; padding: 2px 12px;
                   background: {NAVY}; color: white; border-radius: 4px; }}
QPushButton {{ background: {NAVY}; color: white; border: none; border-radius: 6px; padding: 6px 12px;
              font-weight: bold; font-size: 11pt; }}
QPushButton:hover {{ background: {NAVY_HOVER}; }}
QPushButton:pressed {{ background: {NAVY_PRESSED}; }}
QPushButton:focus {{ border: 2px solid {GOLD}; }}
QPushButton:disabled {{ background: {LIGHT}; color: {DISABLED_TEXT}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; top: -1px; }}
QTabBar::tab {{ background: {LIGHT}; color: {NAVY}; border: 1px solid {BORDER}; border-bottom: none;
               border-top-left-radius: 6px; border-top-right-radius: 6px; padding: 6px 14px;
               margin-right: 2px; font-weight: bold; }}
QTabBar::tab:hover {{ background: {LIGHT_HOVER}; }}
QTabBar::tab:selected {{ background: {NAVY}; color: white; }}
QLineEdit, QComboBox {{ background: {VIEW}; border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 6px; }}
QLineEdit:focus, QComboBox:focus {{ border: 2px solid {GOLD}; }}
QComboBox QAbstractItemView {{ background: {VIEW}; selection-background-color: {GOLD}; selection-color: #000; }}
QPlainTextEdit, QTextEdit, QListView, QTreeView, QTableView {{ background: {VIEW}; alternate-background-color: {ALT};
    border: 1px solid {BORDER}; border-radius: 4px; font-family: "Courier New"; font-size: 10pt;
    selection-background-color: {GOLD}; selection-color: #000; }}
QScrollArea {{ border: none; }}
QCheckBox, QRadioButton {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 13px; height: 13px; background: {VIEW};
    border: 1px solid {BORDER}; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {NAVY}; border: 1px solid {NAVY}; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 6px; background: {LIGHT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {NAVY}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {GOLD}; }}
QProgressBar {{ background: {VIEW}; border: 1px solid {BORDER}; border-radius: 4px; text-align: center;
               max-height: 14px; }}
QProgressBar::chunk {{ background: {NAVY}; border-radius: 3px; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:hover {{ background: {GOLD}; }}
QToolBar {{ background: {BG}; border: none; }}
QFrame#readout {{ background: {NAVY}; border-radius: 8px; }}
QFrame#readout QLabel {{ color: white; background: transparent; }}
QLabel#pdet {{ font-size: 22pt; font-weight: bold; }}
QLabel#pdetTitle, QLabel#src {{ color: {LIGHT}; font-size: 10pt; }}
QLabel#mono {{ font-family: "Courier New"; font-size: 11pt; font-weight: bold; }}
QLabel#hint {{ color: {DISABLED_TEXT}; font-size: 9pt; }}
QFrame#sweep {{ background: {VIEW}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#sweep QLabel {{ background: transparent; }}
QLabel#sweepTitle {{ color: {NAVY}; font-weight: bold; font-size: 11pt; }}
QLabel#sweepText {{ font-family: "Courier New"; font-size: 10pt; font-weight: bold; color: {NAVY}; }}
QProgressBar#sweepBar {{ min-height: 18px; max-height: 18px; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in ((QtGui.QPalette.Window, BG), (QtGui.QPalette.Base, VIEW), (QtGui.QPalette.AlternateBase, ALT),
                      (QtGui.QPalette.Button, NAVY), (QtGui.QPalette.ButtonText, "#FFFFFF"),
                      (QtGui.QPalette.Highlight, GOLD), (QtGui.QPalette.HighlightedText, "#000000"),
                      (QtGui.QPalette.WindowText, "#000000"), (QtGui.QPalette.Text, "#000000")):
        pal.setColor(role, QtGui.QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(EDES_QSS)


# ------------------------------------------------------------------------------------ fields ---
SCAN_FIELDS = [  # (key, label, unit, scale to ScanConfig units, type)
    ("fstart", "Start freq", "GHz", 1e9, float),
    ("fstop", "Stop freq", "GHz", 1e9, float),
    ("nf", "Freq points", "", 1, int),
    ("pstart", "Start P_RF", "dBm", 1, float),
    ("pstop", "Stop P_RF", "dBm", 1, float),
    ("npow", "Power points", "", 1, int),
    ("p_lo", "P_LO", "dBm", 1, float),
    ("offset", "IF offset", "MHz", 1e6, float),
    ("nharm", "Harmonics", "", 1, int),
    ("navg", "Averages", "", 1, int),
    ("settle_s", "Settle", "ms", 1e-3, float),
]
LIVE_FIELDS = [
    ("f_rf", "f_RF", "GHz", 1e9, float),
    ("offset", "IF offset", "MHz", 1e6, float),
    ("p_rf", "P_RF", "dBm", 1, float),
    ("p_lo", "P_LO", "dBm", 1, float),
    ("nharm", "Harmonics", "", 1, int),
    ("navg", "Averages", "", 1, int),
    ("settle_s", "Settle", "ms", 1e-3, float),
    ("interval_s", "Refresh pause", "s", 1, float),
]
SAVE_MODES = {"all points": "all", "key data only": "key"}
TABS = ["DUT (CH2)", "Reference (CH1)", "Harmonic vs f", "Raw FFT", "Maps"]
HIST_LEN = 300


def field_grid(fields, defaults):
    g = W.QGridLayout()
    g.setHorizontalSpacing(6); g.setVerticalSpacing(3)
    g.setColumnStretch(3, 1)
    edits = {}
    for r, (k, lab, unit, sc, _t) in enumerate(fields):
        g.addWidget(W.QLabel(lab), r, 0)
        e = W.QLineEdit(f"{defaults[k] / sc:g}")
        e.setAlignment(Qt.AlignRight)
        e.setFixedWidth(90)
        g.addWidget(e, r, 1)
        g.addWidget(W.QLabel(unit), r, 2)
        edits[k] = e
    return g, edits


def read_fields(fields, edits):
    out = {}
    for k, _l, _u, sc, typ in fields:
        x = float(edits[k].text()) * sc
        out[k] = int(round(x)) if typ is int else x
    return out


def _mmss(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def num(edit, default):
    try:
        return float(edit.text())
    except ValueError:
        return default


class PlotTab(W.QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)


# --------------------------------------------------------------------------------------- app ---
class App(W.QMainWindow):
    def __init__(self, demo=False):
        super().__init__()
        self.demo = demo
        self.setWindowTitle(f"bench_v3 harmonic receiver  v{GUI_VERSION}" + ("  [DEMO]" if demo else ""))
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker, self.live, self.mode = None, None, "idle"
        self.res, self.sel = None, (0, 0)
        self.live_pt, self.hist = None, []
        self.src = "scan"
        self._sp_cache = (None, None)
        self.last_draw, self._pending = 0.0, False
        self.outdir = None          # None: data/<date>/bench_v3
        self.live_count, self.t0 = 0, time.time()
        self.nharm_shown = 0

        split = W.QSplitter(Qt.Horizontal)
        self.setCentralWidget(split)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        left = self._build_left()
        scroll.setWidget(left)
        scroll.setMinimumWidth(left.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width() + 8)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        split.addWidget(scroll)
        split.addWidget(self._build_right())
        split.setStretchFactor(1, 1)
        split.setSizes([scroll.minimumWidth(), 1400])

        self.method.currentIndexChanged.connect(self.on_method)
        self.on_method()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(150)

    # ================================================================== layout
    def _build_left(self):
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        det = W.QGroupBox("Detection")
        dl = W.QVBoxLayout(det)
        self.method = W.QComboBox(); self.method.addItems(list(V.METHODS.values()))
        dl.addWidget(self.method)
        self.method_hint = W.QLabel(); self.method_hint.setObjectName("hint"); self.method_hint.setWordWrap(True)
        dl.addWidget(self.method_hint)
        lay.addWidget(det)
        self.modes = W.QTabWidget()
        lay.addWidget(self.modes)

        # ---- scan tab
        sc = W.QWidget()
        sl = W.QVBoxLayout(sc)
        d = V.ScanConfig3()
        g, self.sedits = field_grid(SCAN_FIELDS, {k: getattr(d, k) for k, *_ in SCAN_FIELDS})
        r = len(SCAN_FIELDS)
        g.addWidget(W.QLabel("Name"), r, 0)
        self.name = W.QLineEdit("dut"); self.name.setFixedWidth(90)
        g.addWidget(self.name, r, 1)
        g.addWidget(W.QLabel("Save"), r + 1, 0)
        self.save_mode = W.QComboBox(); self.save_mode.addItems(list(SAVE_MODES))
        self.save_mode.setFixedWidth(150)
        g.addWidget(self.save_mode, r + 1, 1, 1, 2)
        sl.addLayout(g)
        self.scope_preset = W.QCheckBox("Apply scope preset"); self.scope_preset.setChecked(True)
        sl.addWidget(self.scope_preset)
        self.summary = W.QLabel(); self.summary.setObjectName("hint"); self.summary.setWordWrap(True)
        sl.addWidget(self.summary)
        for e in self.sedits.values():
            e.textChanged.connect(self.update_summary)
        self.save_mode.currentTextChanged.connect(self.update_summary)
        self.update_summary()
        self.b_scan = W.QPushButton("▶  Start scan"); self.b_scan.clicked.connect(self.start_scan)
        sl.addWidget(self.b_scan)
        b = W.QPushButton("Open saved scan…"); b.clicked.connect(lambda: self.open_file())
        sl.addWidget(b)
        sl.addStretch(1)
        self.modes.addTab(sc, "Scan")

        # ---- live tab
        lv = W.QWidget()
        ll = W.QVBoxLayout(lv)
        g, self.ledits = field_grid(LIVE_FIELDS, V.LIVE_DEFAULTS)
        for e in self.ledits.values():
            e.returnPressed.connect(self.apply_live)
        ll.addLayout(g)
        row = W.QHBoxLayout()
        self.rf_on = W.QCheckBox("RF on"); self.lo_on = W.QCheckBox("LO on")
        self.auto_bump = W.QCheckBox("Auto V/div step-up on clip")
        for c in (self.rf_on, self.lo_on, self.auto_bump):
            c.setChecked(True); c.toggled.connect(self.apply_live)
        row.addWidget(self.rf_on); row.addWidget(self.lo_on); row.addStretch(1)
        ll.addLayout(row)
        ll.addWidget(self.auto_bump)
        h = W.QLabel("Enter or Apply sends changes while running"); h.setObjectName("hint")
        ll.addWidget(h)
        self.b_live = W.QPushButton("▶  Start live"); self.b_live.clicked.connect(self.start_live)
        ll.addWidget(self.b_live)
        row = W.QHBoxLayout()
        self.b_apply = W.QPushButton("Apply"); self.b_apply.clicked.connect(self.apply_live)
        self.b_range = W.QPushButton("Auto-range")
        self.b_range.clicked.connect(lambda: self.live and self.live.request("autorange"))
        self.b_snap = W.QPushButton("Snapshot"); self.b_snap.clicked.connect(self.snapshot)
        for b in (self.b_apply, self.b_range, self.b_snap):
            b.setEnabled(False); row.addWidget(b)
        ll.addLayout(row)
        ll.addStretch(1)
        self.modes.addTab(lv, "Live")

        self.b_stop = W.QPushButton("■  Stop (sources off)"); self.b_stop.clicked.connect(self.stop)
        self.b_stop.setEnabled(False)
        lay.addWidget(self.b_stop)

        # ---- view selection
        vw = W.QGroupBox("View")
        g = W.QGridLayout(vw)
        g.addWidget(W.QLabel("Harmonic"), 0, 0)
        self.hbox = W.QHBoxLayout()
        g.addLayout(self.hbox, 0, 1, 1, 2)
        self.hgroup = W.QButtonGroup(self)
        self.hgroup.idClicked.connect(lambda _: self.redraw())
        self._harm_buttons(3)
        g.addWidget(W.QLabel("P_RF"), 1, 0)
        self.p_sel = W.QComboBox()
        self.p_sel.activated.connect(lambda k: self.select(i=k))
        g.addWidget(self.p_sel, 1, 1, 1, 2)
        g.addWidget(W.QLabel("f_RF"), 2, 0)
        self.f_slider = W.QSlider(Qt.Horizontal); self.f_slider.setRange(0, 0)
        self.f_slider.valueChanged.connect(lambda j: self.select(j=j))
        g.addWidget(self.f_slider, 2, 1)
        self.f_lab = W.QLabel("")
        self.f_lab.setMinimumWidth(95)
        g.addWidget(self.f_lab, 2, 2)
        g.addWidget(W.QLabel("Window"), 3, 0)
        self.window = W.QComboBox(); self.window.addItems(["flattop", "hann", "rect"])
        self.window.currentTextChanged.connect(lambda _: self.redraw())
        g.addWidget(self.window, 3, 1)
        self.mask_db = self._small_entry(g, 4, "Phase mask", "15", "dB > floor")
        self.tspan = self._small_entry(g, 5, "Time window", "0.25", "µs")
        self.snr_min = self._small_entry(g, 6, "Map SNR mask", "10", "dB")
        self.follow = W.QCheckBox("Follow newest point"); self.follow.setChecked(True)
        g.addWidget(self.follow, 7, 0, 1, 3)
        b = W.QPushButton("Redraw"); b.clicked.connect(self.redraw)
        g.addWidget(b, 8, 0, 1, 3)
        lay.addWidget(vw)

        self.status = W.QLabel("idle"); self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.logbox = W.QPlainTextEdit(); self.logbox.setReadOnly(True)
        self.logbox.setMinimumHeight(140)
        lay.addWidget(self.logbox, 1)
        return w

    def _small_entry(self, g, row, label, val, unit):
        g.addWidget(W.QLabel(label), row, 0)
        e = W.QLineEdit(val); e.setAlignment(Qt.AlignRight); e.setFixedWidth(70)
        e.returnPressed.connect(self.redraw)
        g.addWidget(e, row, 1)
        g.addWidget(W.QLabel(unit), row, 2)
        return e

    def _harm_buttons(self, n):
        cur = self.nsel() if self.hgroup.buttons() else 1
        for b in self.hgroup.buttons():
            self.hgroup.removeButton(b); b.deleteLater()
        for k in range(1, n + 1):
            b = W.QRadioButton(f"H{k}")
            self.hgroup.addButton(b, k)
            self.hbox.addWidget(b)
        self.hgroup.button(cur if cur <= n else 1).setChecked(True)
        self.nharm_shown = n

    def nsel(self):
        return max(self.hgroup.checkedId(), 1)

    def _build_right(self):
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 6, 6)
        rb = W.QFrame(); rb.setObjectName("readout")
        g = W.QGridLayout(rb)
        g.setContentsMargins(14, 6, 14, 6)
        t = W.QLabel("P_det"); t.setObjectName("pdetTitle")
        g.addWidget(t, 0, 0)
        self.r_pdet = W.QLabel("--- dBm"); self.r_pdet.setObjectName("pdet")
        self.r_pdet.setMinimumWidth(200)
        g.addWidget(self.r_pdet, 1, 0, 2, 1)
        self.r_lines = []
        for k in range(3):
            l = W.QLabel(""); l.setObjectName("mono")
            g.addWidget(l, k, 1)
            self.r_lines.append(l)
        self.r_src = W.QLabel(""); self.r_src.setObjectName("src")
        g.addWidget(self.r_src, 3, 1)
        g.setColumnStretch(1, 1)
        lay.addWidget(rb)

        sw = W.QFrame(); sw.setObjectName("sweep")
        sg = W.QGridLayout(sw)
        sg.setContentsMargins(12, 6, 12, 6); sg.setVerticalSpacing(2)
        t = W.QLabel("Sweep"); t.setObjectName("sweepTitle")
        sg.addWidget(t, 0, 0)
        self.progress = W.QProgressBar(); self.progress.setObjectName("sweepBar")
        self.progress.setTextVisible(False); self.progress.setRange(0, 1); self.progress.setValue(0)
        sg.addWidget(self.progress, 0, 1)
        self.sweep_count = W.QLabel("idle"); self.sweep_count.setObjectName("sweepTitle")
        self.sweep_count.setMinimumWidth(230); self.sweep_count.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sg.addWidget(self.sweep_count, 0, 2)
        self.sweep_lab = W.QLabel("idle"); self.sweep_lab.setObjectName("sweepText")
        sg.addWidget(self.sweep_lab, 1, 1)
        sg.setColumnStretch(1, 1)
        lay.addWidget(sw)

        self.tabs = W.QTabWidget()
        self.ptabs = {}
        for name in TABS:
            pt = PlotTab()
            self.tabs.addTab(pt, name)
            self.ptabs[name] = pt
        self.ptabs["Maps"].canvas.mpl_connect("button_press_event", self.on_map_click)
        self.tabs.currentChanged.connect(lambda _: self.redraw())
        lay.addWidget(self.tabs, 1)
        return w

    # ================================================================== settings
    def scan_config(self):
        kw = read_fields(SCAN_FIELDS, self.sedits)
        name = "".join(ch for ch in self.name.text().strip() if ch.isalnum() or ch in "-_") or "scan"
        return V.ScanConfig3(**kw, name=name, setup_scope=self.scope_preset.isChecked(),
                             save_waves=SAVE_MODES[self.save_mode.currentText()], method=self.method_key())

    def method_key(self):
        return list(V.METHODS)[max(self.method.currentIndex(), 0)]

    def on_method(self, *_):
        het = self.method_key() == "heterodyne"
        if het:
            for e in (self.sedits["nharm"], self.ledits["nharm"]):
                try:
                    if int(float(e.text())) > 2:
                        e.setText("2")
                except ValueError:
                    e.setText("2")
        self.method_hint.setText(
            "LO = n·f_RF − IF, one LO setting and capture per harmonic; every harmonic lands at the IF "
            "(n ≤ 2: LO ≤ 6 GHz)." if het else
            "LO = f_RF − IF; the LO comb puts harmonic n at n·IF; one capture holds all harmonics.")
        self.update_summary()
        self.apply_live()

    def live_settings(self):
        s = read_fields(LIVE_FIELDS, self.ledits)
        s.update(rf_on=self.rf_on.isChecked(), lo_on=self.lo_on.isChecked(), auto_bump=self.auto_bump.isChecked(),
                 method=self.method_key())
        V.check_settings(s["f_rf"], s["offset"], s["p_rf"], s["p_lo"], s["nharm"], s["method"])
        if s["navg"] < 1 or s["nharm"] < 1:
            raise ValueError("harmonics and averages must be >= 1")
        return s

    def update_summary(self, *_):
        try:
            c = self.scan_config()
            n = c.nf * c.npow
            step = (c.fstop - c.fstart) / max(c.nf - 1, 1) / 1e6
            pstep = (c.pstop - c.pstart) / max(c.npow - 1, 1)
            est = (n * 1.05 * c.navg + c.npow * c.autorange_freqs * 1.0) * c.ncap
            disk = n * c.ncap * 3 * 2 * 20000 / 1e6 if c.save_waves == "all" else 0
            los = "\n".join(f"LO{' H' + str(k) if c.method == 'heterodyne' else ''} "
                            f"{V.lo_freq(c.fstart, c.offset, k, c.method)/1e9:.4f}–"
                            f"{V.lo_freq(c.fstop, c.offset, k, c.method)/1e9:.4f} GHz"
                            for k in range(1, c.ncap + 1))
            c.check()
            self.summary.setText(f"{n} points × {c.ncap} capture{'s' if c.ncap > 1 else ''}: {step:g} MHz × "
                                 f"{pstep:g} dB steps\n{los}\n~{est/60:.0f} min"
                                 + (f", ~{disk:.0f} MB records" if disk else ""))
        except Exception as e:
            self.summary.setText(f"(invalid: {e})")

    # ================================================================== run control
    def _busy(self, mode):
        self.mode = mode
        idle = mode == "idle"
        self.b_scan.setEnabled(idle); self.b_live.setEnabled(idle); self.b_stop.setEnabled(not idle)
        for b in (self.b_apply, self.b_range, self.b_snap):
            b.setEnabled(mode == "live")
        self.method.setEnabled(mode != "scan")

    def _confirm(self, title, text):
        return self.demo or W.QMessageBox.question(self, title, text) == W.QMessageBox.Yes

    def start_scan(self):
        try:
            cfg = self.scan_config()
            cfg.check()
        except Exception as e:
            W.QMessageBox.critical(self, "Invalid setup", str(e)); return
        if not self._confirm("Start scan", f"Turn on RF and LO and scan {cfg.npow} × {cfg.nf} points?\n"
                                           f"P_RF {cfg.pstart:+g}..{cfg.pstop:+g} dBm, P_LO {cfg.p_lo:+g} dBm, "
                                           f"{cfg.fstart/1e9:g}–{cfg.fstop/1e9:g} GHz\n"
                                           f"Save: {self.save_mode.currentText()}"):
            return
        self.stop_event.clear()
        self.res, self.src, self.t0 = None, "scan", time.time()
        self.progress.setRange(0, cfg.nf * cfg.npow); self.progress.setValue(0)
        self.sweep_count.setText(f"0 / {cfg.nf * cfg.npow} points")
        self.sweep_lab.setText(f"{V.METHODS[cfg.method]}: starting…")
        self.scan_cfg = cfg
        self._busy("scan")
        self.log(f"start {cfg.name}: {V.METHODS[cfg.method]}, {cfg.npow} x {cfg.nf}, save {cfg.save_waves}")

        def work():
            try:
                res, base = V.run_scan(cfg, on_point=lambda r, i, j: self.q.put(("point", r, i, j)),
                                       on_row=lambda r, i: self.q.put(("row", r, i)),
                                       stop_event=self.stop_event, log=lambda s: self.q.put(("log", s)),
                                       demo=self.demo, outdir=self.outdir,
                                       on_step=lambda s: self.q.put(("step", s)))
                self.q.put(("scan_done", res, base, cfg))
            except Exception as e:
                self.q.put(("log", "ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip()))
                self.q.put(("scan_done", None, None, cfg))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def start_live(self):
        try:
            s = self.live_settings()
        except Exception as e:
            W.QMessageBox.critical(self, "Invalid live setting", str(e)); return
        los = ", ".join(f"{V.lo_freq(s['f_rf'], s['offset'], k, s['method'])/1e9:g}"
                        for k in range(1, V.n_captures(s['method'], s['nharm']) + 1))
        if not self._confirm("Start live", f"Turn on RF {s['p_rf']:+g} dBm at {s['f_rf']/1e9:g} GHz and LO "
                                           f"{s['p_lo']:+g} dBm at {los} GHz ({V.METHODS[s['method']]}) and "
                                           f"capture continuously?"):
            return
        self.stop_event.clear()
        self.live = V.LiveSession(s, demo=self.demo, setup_scope=self.scope_preset.isChecked(),
                                  log=lambda m: self.q.put(("log", m)))
        self.hist, self.src = [], "live"
        self.progress.setRange(0, 0)          # busy indicator
        self.sweep_count.setText("LIVE")
        self.sweep_lab.setText(f"LIVE ({V.METHODS[s['method']]}): starting…")
        self.live_count = 0
        self._busy("live")
        self.log("live start")

        def work():
            try:
                self.live.run(lambda pt: self.q.put(("live", pt)), self.stop_event)
            except Exception as e:
                self.q.put(("log", "ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip()))
            self.q.put(("live_done",))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def apply_live(self, *_):
        if self.mode != "live" or self.live is None:
            return
        try:
            self.live.update(**self.live_settings())
            self.status.setText("live settings sent")
        except Exception as e:
            W.QMessageBox.critical(self, "Invalid live setting", str(e))

    def snapshot(self):
        if self.live_pt is None:
            return
        base = V.save_snapshot(self.live_pt, "live", outdir=self.outdir)
        self.log(f"snapshot saved: {os.path.relpath(base, S.ROOT)}")

    def stop(self):
        self.stop_event.set()
        self.status.setText("stopping after the current capture…")

    # ================================================================== queue
    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self.log(msg[1])
                elif kind == "point":
                    _, res, i, j = msg
                    if self.res is not res:
                        self.set_result(res)
                    k = i * len(res.F) + j + 1
                    self.progress.setValue(k)
                    ntot = res.F.size * res.P.size
                    self.sweep_count.setText(f"{k} / {ntot} points  ({100 * k // ntot}%)")
                    el = time.time() - self.t0
                    eta = el / k * (res.F.size * res.P.size - k)
                    self.status.setText(f"point {k}/{res.F.size*res.P.size}, ETA {eta/60:.1f} min")
                    self.sweep_lab.setText(
                        f"{V.METHODS[res.cfg.method]}   row {i+1}/{res.P.size}  P_RF {res.P[i]:+.2f} dBm   "
                        f"f_RF {res.F[j]/1e9:.4f} GHz ({j+1}/{res.F.size})   elapsed {_mmss(el)}   ETA {_mmss(eta)}")
                    if self.follow.isChecked():
                        self.select(i, j, draw=False)
                    self._pending = True
                elif kind == "row":
                    self._pending = True
                elif kind == "step":
                    self.sweep_lab.setText(msg[1])
                elif kind == "scan_done":
                    _, res, base, cfg = msg
                    if res is not None and self.res is not res:
                        self.set_result(res)
                    self._busy("idle")
                    self.status.setText("finished" + (f": {os.path.relpath(base, S.ROOT)}" if base else ""))
                    done = self.progress.value()
                    self.sweep_count.setText(("done" if res is not None and done == self.progress.maximum()
                                              else "stopped") + f"  {done} / {self.progress.maximum()}")
                    self.sweep_lab.setText(f"finished in {_mmss(time.time() - self.t0)}"
                                           + (f"   {os.path.basename(base)}" if base else ""))
                    if res is not None and cfg.save_waves == "all":
                        self.save_mode.setCurrentText("key data only")
                        self.log("next scan will save key data only (change 'Save' to keep records)")
                    self._pending = True
                elif kind == "live":
                    pt = msg[1]
                    self.live_pt = pt
                    self.hist = (self.hist + [pt])[-HIST_LEN:]
                    self.live_count += 1
                    los = ", ".join(f"{c['f_lo']/1e9:.4f}" for c in pt["caps"])
                    self.sweep_lab.setText(f"LIVE ({V.METHODS[pt['method']]})   capture #{self.live_count}   "
                                           f"f_RF {pt['f_rf']/1e9:.4f} GHz   LO {los} GHz   "
                                           f"P_RF {pt['p_rf']:+.2f} dBm")
                    self.src = "live"
                    if pt["nharm"] != self.nharm_shown:
                        self._harm_buttons(pt["nharm"])
                    self._pending = True
                elif kind == "live_done":
                    self.progress.setRange(0, 1); self.progress.setValue(0)
                    self.sweep_count.setText("idle")
                    self.sweep_lab.setText(f"live stopped after {self.live_count} captures")
                    self._busy("idle")
                    self.status.setText("live stopped")
        except queue.Empty:
            pass
        if self._pending and time.time() - self.last_draw > 0.25:
            self._pending = False
            self.redraw()

    # ================================================================== selection / display
    def set_result(self, res):
        self.res = res
        self.p_sel.blockSignals(True)
        self.p_sel.clear(); self.p_sel.addItems([f"{p:+.2f} dBm" for p in res.P])
        self.p_sel.blockSignals(False)
        self.f_slider.blockSignals(True)
        self.f_slider.setRange(0, len(res.F) - 1)
        self.f_slider.blockSignals(False)
        if res.cfg.nharm != self.nharm_shown:
            self._harm_buttons(res.cfg.nharm)
        self.select(0, 0, draw=False)

    def select(self, i=None, j=None, draw=True):
        if self.res is None:
            return
        i = self.sel[0] if i is None else max(0, min(int(i), len(self.res.P) - 1))
        j = self.sel[1] if j is None else max(0, min(int(j), len(self.res.F) - 1))
        changed = (i, j) != self.sel
        self.sel = (i, j)
        self.p_sel.blockSignals(True); self.p_sel.setCurrentIndex(i); self.p_sel.blockSignals(False)
        self.f_slider.blockSignals(True); self.f_slider.setValue(j); self.f_slider.blockSignals(False)
        self.f_lab.setText(f"{self.res.F[j]/1e9:.4f} GHz")
        if draw and (changed or self.src != "scan"):
            self.src = "scan"
            self.redraw()

    def current_point(self):
        if self.src == "live":
            return self.live_pt
        if self.res is None:
            return None
        i, j = self.sel
        return self.res.point(i, j) if self.res.measured(i, j) else None

    def spectra(self, pt):
        ck = pt.get("cap_n") if pt.get("method") == "heterodyne" else 0
        if self.src == "live":
            key = ("live", pt.get("time"), self.window.currentText(), ck)
        else:
            key = ("scan", id(self.res), self.sel, float(self.res.t_point[self.sel]), self.window.currentText(), ck)
        if self._sp_cache[0] != key:
            self._sp_cache = (key, V.spectra(pt, self.window.currentText()))
        return self._sp_cache[1]

    def update_readout(self, pt):
        if pt is None:
            self.r_pdet.setText("--- dBm")
            for l in self.r_lines:
                l.setText("")
            self.r_src.setText("no point")
            return
        self.r_pdet.setText(f"{pt['pdet']:+.2f} dBm" if np.isfinite(pt["pdet"]) else "--- dBm")
        k = min(self.nsel(), len(pt["ch1"])) - 1
        over = pt.get("over") or [False, False]
        vd = pt.get("vdiv") or (np.nan, np.nan)
        self.r_lines[0].setText(f"V_det {pt['vdet']:.3f} V   f_RF {pt['f_rf']/1e9:.4f} GHz   "
                                f"P_RF {pt['p_rf']:+.2f} dBm   P_LO {pt['p_lo']:+.2f} dBm   "
                                f"f_LO {pt['f_lo']/1e9:.4f} GHz   f_IF {pt.get('cap_f_if', pt['f_if'])/1e6:.4f} MHz")
        self.r_lines[1].setText(f"H{k+1}  CH1 {pt['p1_dbm'][k]:+7.2f} dBm (SNR {pt['snr1'][k]:3.0f})   "
                                f"CH2 {pt['p2_dbm'][k]:+7.2f} dBm (SNR {pt['snr2'][k]:3.0f})   "
                                f"CH2−P_det {pt['amp_db'][k]:+.2f} dB")
        clip = ("   CLIP " + "/".join(f"CH{c}" for c, o in zip((1, 2), over) if o)) if any(over) else ""
        self.r_lines[2].setText(f"H{k+1}  ∠CH2−∠CH1 {pt['phase_deg'][k]:+7.1f}°   "
                                + (f"∠CH2−n∠CH1₁ {pt['phase_xp_deg'][k]:+7.1f}°   " if np.isfinite(pt['phase_xp_deg'][k])
                                   else "∠CH2−n∠CH1₁    n/a   ") +
                                f"V/div {vd[0]*1e3:g}/{vd[1]*1e3:g} mV{clip}")
        if self.src == "live":
            src = "LIVE" + ("" if pt.get("rf_on", True) else " (RF off)") + ("" if pt.get("lo_on", True) else " (LO off)")
        else:
            src = f"scan point P {self.sel[0]+1}/{len(self.res.P)}, f {self.sel[1]+1}/{len(self.res.F)}"
        self.r_src.setText(src)

    def redraw(self):
        self.last_draw = time.time()
        pt = V.view(self.current_point(), self.nsel())
        self.update_readout(pt)
        tab = TABS[self.tabs.currentIndex()]
        fig = self.ptabs[tab].fig
        n = self.nsel()
        try:
            sp = self.spectra(pt) if pt is not None and pt.get("t") is not None else None
            if tab in ("DUT (CH2)", "Reference (CH1)"):
                PV.draw_channel(fig, pt, 2 if tab.startswith("DUT") else 1, n, sp=sp,
                                window=self.window.currentText(), mask_db=num(self.mask_db, 15),
                                tspan=num(self.tspan, 0.25) * 1e-6)
            elif tab == "Raw FFT":
                PV.draw_raw(fig, pt, sp=sp)
            elif tab == "Harmonic vs f":
                if self.src == "live":
                    PV.draw_live_history(fig, self.hist, n)
                elif self.res is not None:
                    PV.draw_harm_vs_f(fig, self.res, *self.sel, min(n, self.res.cfg.nharm),
                                      snr_min=num(self.snr_min, 10))
                else:
                    PV._empty(fig, "run or open a scan")
            elif tab == "Maps":
                if self.res is not None:
                    S.plot_maps(self.res, fig=fig, snr_min=num(self.snr_min, 10))
                    if fig._suptitle is not None:
                        fig._suptitle.set_text(fig._suptitle.get_text().replace("bench_v2", f"bench_v3 ({V.METHODS[self.res.cfg.method]})"))
                    if self.src == "scan":
                        i, j = self.sel
                        for ax in fig.axes:
                            if ax.get_label() != "<colorbar>":
                                ax.plot(self.res.F[j] / 1e9, self.res.P[i], "o", mfc="none", mec="r", ms=10)
                else:
                    PV._empty(fig, "run or open a scan")
        except Exception as e:
            PV._empty(fig, f"plot error: {e!r}")
            self.log("plot error: " + traceback.format_exc().strip().splitlines()[-1])
        self.ptabs[tab].canvas.draw_idle()

    def on_map_click(self, ev):
        if self.res is None or ev.inaxes is None or ev.xdata is None or ev.inaxes.get_label() == "<colorbar>":
            return
        j = int(np.argmin(np.abs(self.res.F / 1e9 - ev.xdata)))
        i = int(np.argmin(np.abs(self.res.P - ev.ydata)))
        self.follow.setChecked(False)
        self.src = "scan"
        self.select(i, j)
        self.redraw()

    def open_file(self, path=None):
        path = path or W.QFileDialog.getOpenFileName(self, "Open scan", os.path.join(S.ROOT, "data"),
                                                     "bench_v2/v3 scan (*.npz)")[0]
        if not path:
            return
        res, meta = V.load(path)
        c = res.cfg
        for k, _l, _u, sc, _t in SCAN_FIELDS:
            self.sedits[k].setText(f"{getattr(c, k) / sc:g}")
        self.name.setText(c.name)
        self.src = "scan"
        self.set_result(res)
        w = os.path.exists(res.waves.path)
        self.status.setText(f"loaded {os.path.basename(path)} ({meta.get('status', '?')})"
                            + ("" if w else "; no waveform file: key data only"))
        self.redraw()

    def log(self, s):
        self.logbox.appendPlainText(time.strftime("%H:%M:%S ") + s)

    def closeEvent(self, ev):
        if self.worker and self.worker.is_alive():
            if not self.demo and W.QMessageBox.question(self, "Running", "Stop (sources off) and quit?") \
                    != W.QMessageBox.Yes:
                ev.ignore(); return
            self.stop_event.set()
            self.worker.join(timeout=30)
        ev.accept()


# -------------------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="simulated bench, no instruments")
    ap.add_argument("--load", help="open a saved .npz")
    ap.add_argument("--selftest", help="demo: small scan + live, save one screenshot per tab with this path prefix")
    a = ap.parse_args()
    app = W.QApplication(sys.argv)
    apply_theme(app)
    win = App(demo=a.demo or bool(a.selftest))
    scr = app.primaryScreen().availableGeometry()
    win.resize(int(scr.width() * 0.92), int(scr.height() * 0.88))
    win.move(scr.x() + int(scr.width() * 0.04), scr.y() + int(scr.height() * 0.03))
    win.show()
    if a.load:
        win.open_file(a.load)
    if a.selftest:
        selftest(app, win, a.selftest)
    sys.exit(app.exec())


def selftest(app, win, prefix):
    """Small demo scan, then live mode with a P_RF change; window grab + figure per tab."""
    win.outdir = os.path.join(os.path.dirname(os.path.abspath(prefix)), "bench_v3_selftest")
    win.sedits["nf"].setText("21"); win.sedits["npow"].setText("4"); win.sedits["settle_s"].setText("0")
    win.method.setCurrentIndex(list(V.METHODS).index("heterodyne"))

    def shot(tag):
        win.redraw(); app.processEvents()
        tab = TABS[win.tabs.currentIndex()]
        win.ptabs[tab].canvas.draw(); app.processEvents()
        win.grab().save(f"{prefix}_{tag}.png")
        win.ptabs[tab].fig.savefig(f"{prefix}_{tag}_fig.png", dpi=80)

    steps = [(lambda: win.select(2, 10), 300), (lambda: win.hgroup.button(2).setChecked(True), 100)]
    for k in range(len(TABS)):
        steps += [(lambda k=k: win.tabs.setCurrentIndex(k), 500), (lambda k=k: shot(f"scan_{k}"), 300)]
    steps += [(lambda: (win.modes.setCurrentIndex(1), win.start_live()), 2500),
              (lambda: (win.ledits["p_rf"].setText("6"), win.apply_live()), 2500),
              (lambda: win.tabs.setCurrentIndex(0), 500), (lambda: shot("live_0"), 300),
              (lambda: win.tabs.setCurrentIndex(2), 500), (lambda: shot("live_2"), 300),
              (win.stop, 1500), (win.close, 100)]

    def run(i=0):
        if i < len(steps):
            fn, delay = steps[i]
            fn()
            QtCore.QTimer.singleShot(delay, lambda: run(i + 1))

    def wait_scan():
        if win.worker and win.worker.is_alive():
            QtCore.QTimer.singleShot(300, wait_scan)
        else:
            QtCore.QTimer.singleShot(500, run)

    def go():
        win.start_scan()
        QtCore.QTimer.singleShot(500, wait_scan)

    QtCore.QTimer.singleShot(800, go)


if __name__ == "__main__":
    main()
