"""bench_v3 GUI: bench_v2 scan + waveform/spectrum views per point + live (CW) mode.

    python test_codes/bench_v3_gui.py              # real instruments (E4438C .10, N5181A .12, DSO5014A)
    python test_codes/bench_v3_gui.py --demo       # simulated bench, no instruments touched
    python test_codes/bench_v3_gui.py --load data/<date>/bench_v3/dut_123456.npz   (bench_v2 .npz also opens)

Left: Scan tab (same settings as bench_v2 + waveform saving) and Live tab (f_RF, IF offset, P_RF, P_LO,
harmonics, averages, settle, refresh, RF/LO on, auto V/div; changes apply while running). View box:
harmonic, P_RF and f_RF to show, FFT window, phase mask, time window.
Top: P_det readout. Tabs: DUT (CH2), Reference (CH1), Harmonic vs f (live: vs time), Raw FFT, Maps.

Waveform saving: "all points" writes every raw record to <base>_wave.h5. After a scan that saved all
points finishes, the selector moves to "key data only" for the next scan (the user's 12/09 request);
change it back by hand if needed.
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, os, queue, threading, time, traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import bench_v2_scan as S
import bench_v3_scan as V
import plot_bench_v3 as PV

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
SAVE_MODES = {"all points (raw records)": "all", "key data only": "key"}
TABS = ["DUT (CH2)", "Reference (CH1)", "Harmonic vs f", "Raw FFT", "Maps"]
HIST_LEN = 300


def field_grid(parent, fields, defaults):
    vars_ = {}
    for r, (k, lab, unit, sc, typ) in enumerate(fields):
        ttk.Label(parent, text=lab).grid(row=r, column=0, sticky="w", pady=1)
        v = tk.StringVar(value=f"{defaults[k] / sc:g}")
        e = ttk.Entry(parent, textvariable=v, width=9, justify="right")
        e.grid(row=r, column=1, padx=4)
        ttk.Label(parent, text=unit).grid(row=r, column=2, sticky="w")
        vars_[k] = (v, e)
    return vars_


def read_fields(fields, vars_):
    out = {}
    for k, lab, unit, sc, typ in fields:
        x = float(vars_[k][0].get()) * sc
        out[k] = int(round(x)) if typ is int else x
    return out


class App:
    def __init__(self, root, demo=False):
        self.root, self.demo = root, demo
        root.title("bench_v3 harmonic receiver" + ("  [DEMO]" if demo else ""))
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker, self.live, self.mode = None, None, "idle"     # idle | scan | live
        self.res, self.sel = None, (0, 0)
        self.live_pt, self.hist = None, []
        self.src = "scan"           # what the plots show: "scan" (res, sel) or "live" (live_pt)
        self._sp_cache = (None, None, None)
        self.last_draw = 0.0
        self.outdir = None          # None: data/<date>/bench_v3

        left = ttk.Frame(root, padding=6)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self._build_left(left)
        self._build_right(right)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(150, self.poll)

    # ================================================================== layout
    def _build_left(self, left):
        self.modes = ttk.Notebook(left)
        self.modes.pack(fill=tk.X)
        # ---- scan tab
        sc = ttk.Frame(self.modes, padding=6)
        self.modes.add(sc, text="Scan")
        d = V.ScanConfig3()
        box = ttk.Frame(sc)
        box.pack(fill=tk.X)
        self.svars = field_grid(box, SCAN_FIELDS, {k: getattr(d, k) for k, *_ in SCAN_FIELDS})
        r = len(SCAN_FIELDS)
        ttk.Label(box, text="Name").grid(row=r, column=0, sticky="w", pady=1)
        self.name = tk.StringVar(value="dut")
        ttk.Entry(box, textvariable=self.name, width=9).grid(row=r, column=1, padx=4)
        ttk.Label(box, text="Save").grid(row=r + 1, column=0, sticky="w", pady=1)
        self.save_mode = tk.StringVar(value=list(SAVE_MODES)[0])
        ttk.Combobox(box, textvariable=self.save_mode, values=list(SAVE_MODES), state="readonly",
                     width=22).grid(row=r + 1, column=1, columnspan=2, sticky="w", padx=4)
        self.scope_preset = tk.BooleanVar(value=True)
        ttk.Checkbutton(sc, text="Apply scope preset", variable=self.scope_preset).pack(anchor="w")
        self.summary = ttk.Label(sc, text="", foreground="#555")
        self.summary.pack(anchor="w", pady=(2, 4))
        for v, _ in self.svars.values():
            v.trace_add("write", lambda *a: self.update_summary())
        self.save_mode.trace_add("write", lambda *a: self.update_summary())
        self.update_summary()
        self.b_scan = ttk.Button(sc, text="▶ Start scan", command=self.start_scan)
        self.b_scan.pack(fill=tk.X)
        ttk.Button(sc, text="Open saved scan…", command=self.open_file).pack(fill=tk.X, pady=2)

        # ---- live tab
        lv = ttk.Frame(self.modes, padding=6)
        self.modes.add(lv, text="Live")
        box = ttk.Frame(lv)
        box.pack(fill=tk.X)
        self.lvars = field_grid(box, LIVE_FIELDS, V.LIVE_DEFAULTS)
        for v, e in self.lvars.values():
            e.bind("<Return>", lambda ev: self.apply_live())
        self.rf_on = tk.BooleanVar(value=True)
        self.lo_on = tk.BooleanVar(value=True)
        self.auto_bump = tk.BooleanVar(value=True)
        cb = ttk.Frame(lv)
        cb.pack(fill=tk.X, pady=(2, 0))
        ttk.Checkbutton(cb, text="RF on", variable=self.rf_on, command=self.apply_live).pack(side=tk.LEFT)
        ttk.Checkbutton(cb, text="LO on", variable=self.lo_on, command=self.apply_live).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(lv, text="Auto V/div step-up on clip", variable=self.auto_bump,
                        command=self.apply_live).pack(anchor="w")
        ttk.Label(lv, text="Enter or Apply sends changes while running", foreground="#555").pack(anchor="w")
        self.b_live = ttk.Button(lv, text="▶ Start live", command=self.start_live)
        self.b_live.pack(fill=tk.X, pady=(4, 0))
        row = ttk.Frame(lv)
        row.pack(fill=tk.X, pady=2)
        self.b_apply = ttk.Button(row, text="Apply", command=self.apply_live, state=tk.DISABLED)
        self.b_apply.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.b_range = ttk.Button(row, text="Auto-range", command=lambda: self.live and self.live.request("autorange"),
                                  state=tk.DISABLED)
        self.b_range.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.b_snap = ttk.Button(row, text="Save snapshot", command=self.snapshot, state=tk.DISABLED)
        self.b_snap.pack(side=tk.LEFT, expand=True, fill=tk.X)

        self.b_stop = ttk.Button(left, text="■ Stop (sources off)", command=self.stop, state=tk.DISABLED)
        self.b_stop.pack(fill=tk.X, pady=(6, 2))

        # ---- view selection
        vw = ttk.LabelFrame(left, text="View", padding=6)
        vw.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(vw, text="Harmonic").grid(row=0, column=0, sticky="w")
        self.hframe = ttk.Frame(vw)
        self.hframe.grid(row=0, column=1, columnspan=2, sticky="w")
        self.nsel = tk.IntVar(value=1)
        self._harm_buttons(3)
        ttk.Label(vw, text="P_RF").grid(row=1, column=0, sticky="w")
        self.p_sel = ttk.Combobox(vw, state="readonly", width=12)
        self.p_sel.grid(row=1, column=1, columnspan=2, sticky="w", pady=1)
        self.p_sel.bind("<<ComboboxSelected>>", lambda e: self.select(i=self.p_sel.current()))
        ttk.Label(vw, text="f_RF").grid(row=2, column=0, sticky="w")
        self.f_scale = tk.Scale(vw, from_=0, to=0, orient=tk.HORIZONTAL, showvalue=False, length=150,
                                command=lambda s: self.select(j=int(float(s))))
        self.f_scale.grid(row=2, column=1, sticky="w")
        self.f_lab = ttk.Label(vw, text="", width=10)
        self.f_lab.grid(row=2, column=2, sticky="w")
        ttk.Label(vw, text="Window").grid(row=3, column=0, sticky="w")
        self.window = tk.StringVar(value="flattop")
        w = ttk.Combobox(vw, textvariable=self.window, values=["flattop", "hann", "rect"], state="readonly", width=8)
        w.grid(row=3, column=1, sticky="w", pady=1)
        w.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        self.mask_db = self._small_entry(vw, 4, "Phase mask", "15", "dB > floor")
        self.tspan = self._small_entry(vw, 5, "Time window", "0.25", "µs")
        self.snr_min = self._small_entry(vw, 6, "Map SNR mask", "10", "dB")
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(vw, text="Follow newest point", variable=self.follow).grid(row=7, column=0, columnspan=3,
                                                                                   sticky="w")
        ttk.Button(vw, text="Redraw", command=self.redraw).grid(row=8, column=0, columnspan=3, sticky="ew")

        self.progress = ttk.Progressbar(left, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(8, 2))
        self.status = ttk.Label(left, text="idle", wraplength=260)
        self.status.pack(fill=tk.X)
        self.logbox = tk.Text(left, width=38, height=8, font=("Consolas", 8), wrap="word")
        self.logbox.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _small_entry(self, parent, row, label, val, unit):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        v = tk.StringVar(value=val)
        e = ttk.Entry(parent, textvariable=v, width=6, justify="right")
        e.grid(row=row, column=1, sticky="w", pady=1)
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(parent, text=unit).grid(row=row, column=2, sticky="w")
        return v

    def _harm_buttons(self, n):
        for w in self.hframe.winfo_children():
            w.destroy()
        if self.nsel.get() > n:
            self.nsel.set(1)
        for k in range(1, n + 1):
            ttk.Radiobutton(self.hframe, text=f"H{k}", value=k, variable=self.nsel,
                            command=self.redraw).pack(side=tk.LEFT)
        self.nharm_shown = n

    def _build_right(self, right):
        rb = tk.Frame(right, bg="#1d2530", padx=10, pady=4)
        rb.pack(fill=tk.X)
        big = ("Segoe UI", 20, "bold")
        tk.Label(rb, text="P_det", fg="#9fb3c8", bg="#1d2530", font=("Segoe UI", 10)).grid(row=0, column=0, sticky="w")
        self.r_pdet = tk.Label(rb, text="--- dBm", fg="#7CFC9A", bg="#1d2530", font=big, width=11, anchor="w")
        self.r_pdet.grid(row=1, column=0, rowspan=2, sticky="w")
        self.r_lines = []
        for k in range(3):
            l = tk.Label(rb, text="", fg="#e8eef4", bg="#1d2530", font=("Consolas", 10), anchor="w")
            l.grid(row=k, column=1, sticky="w", padx=(16, 0))
            self.r_lines.append(l)
        self.r_src = tk.Label(rb, text="", fg="#9fb3c8", bg="#1d2530", font=("Segoe UI", 9))
        self.r_src.grid(row=0, column=2, sticky="e", padx=(20, 0))
        rb.columnconfigure(1, weight=1)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        self.figs, self.canvases = {}, {}
        for name in TABS:
            fr = ttk.Frame(self.tabs)
            self.tabs.add(fr, text=name)
            fig = Figure(figsize=(10, 6))
            cv = FigureCanvasTkAgg(fig, master=fr)
            NavigationToolbar2Tk(cv, fr).update()
            cv.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.figs[name], self.canvases[name] = fig, cv
        self.canvases["Maps"].mpl_connect("button_press_event", self.on_map_click)
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self.root.after(60, self.redraw))   # after the tab is laid out

    # ================================================================== settings
    def scan_config(self):
        kw = read_fields(SCAN_FIELDS, self.svars)
        name = "".join(ch for ch in self.name.get().strip() if ch.isalnum() or ch in "-_") or "scan"
        return V.ScanConfig3(**kw, name=name, setup_scope=self.scope_preset.get(),
                             save_waves=SAVE_MODES[self.save_mode.get()])

    def live_settings(self):
        s = read_fields(LIVE_FIELDS, self.lvars)
        s.update(rf_on=self.rf_on.get(), lo_on=self.lo_on.get(), auto_bump=self.auto_bump.get())
        V.check_settings(s["f_rf"], s["offset"], s["p_rf"], s["p_lo"], s["nharm"])
        if s["navg"] < 1 or s["nharm"] < 1:
            raise ValueError("harmonics and averages must be >= 1")
        return s

    def update_summary(self):
        try:
            c = self.scan_config()
            n = c.nf * c.npow
            step = (c.fstop - c.fstart) / max(c.nf - 1, 1) / 1e6
            pstep = (c.pstop - c.pstart) / max(c.npow - 1, 1)
            est = n * 1.05 * c.navg + c.npow * c.autorange_freqs * 1.0
            disk = n * 3 * 2 * 20000 / 1e6 if c.save_waves == "all" else 0
            self.summary.config(text=f"{n} points: {step:g} MHz x {pstep:g} dB steps\n"
                                     f"LO {(c.fstart-c.offset)/1e9:.4f}-{(c.fstop-c.offset)/1e9:.4f} GHz, "
                                     f"~{est/60:.0f} min" + (f", ~{disk:.0f} MB records" if disk else ""))
        except Exception:
            self.summary.config(text="(invalid entry)")

    # ================================================================== run control
    def _busy(self, mode):
        self.mode = mode
        idle = mode == "idle"
        self.b_scan.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.b_live.config(state=tk.NORMAL if idle else tk.DISABLED)
        self.b_stop.config(state=tk.DISABLED if idle else tk.NORMAL)
        for b in (self.b_apply, self.b_range, self.b_snap):
            b.config(state=tk.NORMAL if mode == "live" else tk.DISABLED)

    def start_scan(self):
        try:
            cfg = self.scan_config()
            cfg.check()
        except Exception as e:
            messagebox.showerror("Invalid setup", str(e)); return
        if not self.demo and not messagebox.askokcancel(
                "Start scan", f"Turn on RF and LO and scan {cfg.npow} x {cfg.nf} points?\n"
                              f"P_RF {cfg.pstart:+g}..{cfg.pstop:+g} dBm, P_LO {cfg.p_lo:+g} dBm, "
                              f"{cfg.fstart/1e9:g}-{cfg.fstop/1e9:g} GHz\nSave: {self.save_mode.get()}"):
            return
        self.stop_event.clear()
        self.res, self.src, self.t0 = None, "scan", time.time()
        self.progress.config(maximum=cfg.nf * cfg.npow, value=0)
        self._busy("scan")
        self.log(f"start {cfg.name}: {cfg.npow} x {cfg.nf}, save {cfg.save_waves}")

        def work():
            try:
                res, base = V.run_scan(cfg, on_point=lambda r, i, j: self.q.put(("point", r, i, j)),
                                       on_row=lambda r, i: self.q.put(("row", r, i)),
                                       stop_event=self.stop_event, log=lambda s: self.q.put(("log", s)),
                                       demo=self.demo, outdir=self.outdir)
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
            messagebox.showerror("Invalid live setting", str(e)); return
        if not self.demo and not messagebox.askokcancel(
                "Start live", f"Turn on RF {s['p_rf']:+g} dBm at {s['f_rf']/1e9:g} GHz and LO {s['p_lo']:+g} dBm "
                              f"at {(s['f_rf']-s['offset'])/1e9:g} GHz and capture continuously?"):
            return
        self.stop_event.clear()
        self.live = V.LiveSession(s, demo=self.demo, setup_scope=self.scope_preset.get(),
                                  log=lambda m: self.q.put(("log", m)))
        self.hist, self.src = [], "live"
        self.progress.config(mode="indeterminate")
        self.progress.start(80)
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

    def apply_live(self):
        if self.mode != "live" or self.live is None:
            return
        try:
            s = self.live_settings()
            self.live.update(**s)
            self.status.config(text="live settings sent")
        except Exception as e:
            messagebox.showerror("Invalid live setting", str(e))

    def snapshot(self):
        if self.live_pt is None:
            return
        base = V.save_snapshot(self.live_pt, "live", outdir=self.outdir)
        self.log(f"snapshot saved: {os.path.relpath(base, S.ROOT)}")

    def stop(self):
        self.stop_event.set()
        self.status.config(text="stopping after the current capture…")

    # ================================================================== queue
    def poll(self):
        dirty = False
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
                    self.progress.config(value=k)
                    el = time.time() - self.t0
                    eta = el / k * (res.F.size * res.P.size - k)
                    self.status.config(text=f"point {k}/{res.F.size*res.P.size}, ETA {eta/60:.1f} min")
                    if self.follow.get():
                        self.select(i, j, draw=False)
                    dirty = True
                elif kind == "row":
                    dirty = True
                elif kind == "scan_done":
                    _, res, base, cfg = msg
                    if res is not None and self.res is not res:
                        self.set_result(res)
                    self._busy("idle")
                    self.status.config(text="finished" + (f": {os.path.relpath(base, S.ROOT)}" if base else ""))
                    if res is not None and cfg.save_waves == "all":
                        self.save_mode.set("key data only")
                        self.log("next scan will save key data only (change 'Save' to keep records)")
                    dirty = True
                elif kind == "live":
                    pt = msg[1]
                    self.live_pt = pt
                    self.hist = (self.hist + [pt])[-HIST_LEN:]
                    self.src = "live"
                    if pt["nharm"] != self.nharm_shown:
                        self._harm_buttons(pt["nharm"])
                    dirty = True
                elif kind == "live_done":
                    self.progress.stop()
                    self.progress.config(mode="determinate", value=0)
                    self._busy("idle")
                    self.status.config(text="live stopped")
        except queue.Empty:
            pass
        if dirty and time.time() - self.last_draw > 0.25:
            self.redraw()
        elif dirty:
            self._pending = True
        if getattr(self, "_pending", False) and time.time() - self.last_draw > 0.25:
            self._pending = False
            self.redraw()
        self.root.after(150, self.poll)

    # ================================================================== selection / display
    def set_result(self, res):
        self.res = res
        self.p_sel.config(values=[f"{p:+.2f} dBm" for p in res.P])
        self.f_scale.config(to=len(res.F) - 1)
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
        if self.p_sel.current() != i:
            self.p_sel.current(i)
        if int(self.f_scale.get()) != j:
            self.f_scale.set(j)
        self.f_lab.config(text=f"{self.res.F[j]/1e9:.4f} GHz")
        if draw and (changed or self.src != "scan"):
            self.src = "scan"
            self.redraw()

    def current_point(self):
        if self.src == "live":
            return self.live_pt
        if self.res is None:
            return None
        i, j = self.sel
        if not self.res.measured(i, j):
            return None
        return self.res.point(i, j)

    def spectra(self, pt):
        if self.src == "live":
            key = ("live", pt.get("time"), self.window.get())
        else:
            key = ("scan", id(self.res), self.sel, float(self.res.t_point[self.sel]), self.window.get())
        if self._sp_cache[0] != key:
            self._sp_cache = (key, V.spectra(pt, self.window.get()), pt)
        return self._sp_cache[1]

    def _num(self, var, default):
        try:
            return float(var.get())
        except ValueError:
            return default

    def update_readout(self, pt):
        n = self.nsel.get()
        if pt is None:
            self.r_pdet.config(text="--- dBm")
            for l in self.r_lines:
                l.config(text="")
            self.r_src.config(text="no point")
            return
        self.r_pdet.config(text=f"{pt['pdet']:+.2f} dBm" if np.isfinite(pt["pdet"]) else "--- dBm")
        k = min(n, len(pt["ch1"])) - 1
        over = pt.get("over") or [False, False]
        vd = pt.get("vdiv") or (np.nan, np.nan)
        self.r_lines[0].config(text=f"V_det {pt['vdet']:.3f} V   f_RF {pt['f_rf']/1e9:.4f} GHz   "
                                    f"P_RF {pt['p_rf']:+.2f} dBm   P_LO {pt['p_lo']:+.2f} dBm   "
                                    f"f_IF {pt['f_if']/1e6:.4f} MHz")
        self.r_lines[1].config(text=f"H{k+1}  CH1 {pt['p1_dbm'][k]:+7.2f} dBm (SNR {pt['snr1'][k]:4.0f})   "
                                    f"CH2 {pt['p2_dbm'][k]:+7.2f} dBm (SNR {pt['snr2'][k]:4.0f})   "
                                    f"CH2−P_det {pt['amp_db'][k]:+.2f} dB")
        self.r_lines[2].config(text=f"H{k+1}  ∠CH2−∠CH1 {pt['phase_deg'][k]:+7.1f}°   "
                                    f"∠CH2−n∠CH1₁ {pt['phase_xp_deg'][k]:+7.1f}°   V/div {vd[0]*1e3:g}/"
                                    f"{vd[1]*1e3:g} mV" + ("   CLIP " + "/".join(f"CH{c}" for c, o in
                                                                                zip((1, 2), over) if o)
                                                           if any(over) else ""))
        if self.src == "live":
            src = "LIVE" + ("" if pt.get("rf_on", True) else " (RF off)") + ("" if pt.get("lo_on", True) else
                                                                             " (LO off)")
        else:
            src = f"scan point P {self.sel[0]+1}/{len(self.res.P)}, f {self.sel[1]+1}/{len(self.res.F)}"
        self.r_src.config(text=src)

    def redraw(self):
        self.last_draw = time.time()
        pt = self.current_point()
        self.update_readout(pt)
        tab = TABS[self.tabs.index(self.tabs.select())]
        fig = self.figs[tab]
        n = self.nsel.get()
        try:
            has_wave = pt is not None and pt.get("t") is not None
            sp = self.spectra(pt) if has_wave else None
            if tab == "DUT (CH2)" or tab == "Reference (CH1)":
                PV.draw_channel(fig, pt, 2 if tab.startswith("DUT") else 1, n, sp=sp, window=self.window.get(),
                                mask_db=self._num(self.mask_db, 15), tspan=self._num(self.tspan, 0.25) * 1e-6)
            elif tab == "Raw FFT":
                PV.draw_raw(fig, pt, sp=sp)
            elif tab == "Harmonic vs f":
                if self.src == "live":
                    PV.draw_live_history(fig, self.hist, n)
                elif self.res is not None:
                    PV.draw_harm_vs_f(fig, self.res, *self.sel, min(n, self.res.cfg.nharm),
                                      snr_min=self._num(self.snr_min, 10))
                else:
                    PV._empty(fig, "run or open a scan")
            elif tab == "Maps":
                if self.res is not None:
                    S.plot_maps(self.res, fig=fig, snr_min=self._num(self.snr_min, 10))
                    if fig._suptitle is not None:
                        fig._suptitle.set_text(fig._suptitle.get_text().replace("bench_v2", "bench_v3"))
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
        self.canvases[tab].draw_idle()

    def on_map_click(self, ev):
        if self.res is None or ev.inaxes is None or ev.xdata is None or ev.inaxes.get_label() == "<colorbar>":
            return
        j = int(np.argmin(np.abs(self.res.F / 1e9 - ev.xdata)))
        i = int(np.argmin(np.abs(self.res.P - ev.ydata)))
        self.follow.set(False)
        self.src = "scan"
        self.select(i, j)
        self.redraw()

    def open_file(self, path=None):
        path = path or filedialog.askopenfilename(initialdir=os.path.join(S.ROOT, "data"),
                                                  filetypes=[("bench_v2/v3 scan", "*.npz")])
        if not path:
            return
        res, meta = V.load(path)
        c = res.cfg
        for k, lab, unit, sc, typ in SCAN_FIELDS:
            self.svars[k][0].set(f"{getattr(c, k) / sc:g}")
        self.name.set(c.name)
        self.src = "scan"
        self.set_result(res)
        w = os.path.exists(res.waves.path)
        self.status.config(text=f"loaded {os.path.basename(path)} ({meta.get('status', '?')})"
                                + ("" if w else "; no waveform file: key data only"))
        self.redraw()

    def log(self, s):
        self.logbox.insert(tk.END, time.strftime("%H:%M:%S ") + s + "\n")
        self.logbox.see(tk.END)

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askokcancel("Running", "Stop (sources off) and quit?"):
                return
            self.stop_event.set()
            self.worker.join(timeout=30)
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="simulated bench, no instruments")
    ap.add_argument("--load", help="open a saved .npz")
    ap.add_argument("--selftest", help="demo: small scan + live, save one screenshot per tab with this path prefix")
    a = ap.parse_args()
    root = tk.Tk()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{int(sw * 0.92)}x{int(sh * 0.85)}+{int(sw * 0.04)}+{int(sh * 0.03)}")
    app = App(root, demo=a.demo or bool(a.selftest))
    if a.load:
        app.open_file(a.load)
    if a.selftest:
        selftest(root, app, a.selftest)
    root.mainloop()


def selftest(root, app, prefix):
    import ctypes
    from ctypes import wintypes
    from PIL import ImageGrab
    app.outdir = os.path.join(os.path.dirname(os.path.abspath(prefix)), "bench_v3_selftest")
    app.svars["nf"][0].set("21"); app.svars["npow"][0].set("4"); app.svars["settle_s"][0].set("0")
    steps = []

    def shot(tag):
        def f():
            app.redraw(); root.update(); time.sleep(0.8); root.update_idletasks(); root.update()
            u32 = ctypes.windll.user32
            u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            r = wintypes.RECT()
            u32.GetWindowRect(u32.GetParent(root.winfo_id()), ctypes.byref(r))
            ImageGrab.grab(bbox=(r.left, r.top, r.right, r.bottom), all_screens=True).save(f"{prefix}_{tag}.png")
            app.figs[TABS[app.tabs.index(app.tabs.select())]].savefig(f"{prefix}_{tag}_fig.png", dpi=80)
        return f

    def wait_idle(then):
        def f():
            if app.worker and app.worker.is_alive():
                root.after(300, f)
            else:
                then()
        return f

    def run(i=0):
        if i < len(steps):
            fn, delay = steps[i]
            fn()
            root.after(delay, lambda: run(i + 1))

    def tab(k):
        return lambda: app.tabs.select(k)

    steps += [(app.start_scan, 500)]
    steps += [(wait_idle(lambda: root.after(10, lambda: run(2))), 10 ** 9)]   # resumes at step 2

    after_scan = [(lambda: app.select(2, 10), 300), (lambda: app.nsel.set(2), 100)]
    for k, name in enumerate(TABS):
        after_scan += [(tab(k), 400), (shot(f"scan_{k}"), 300)]
    after_scan += [(lambda: (app.modes.select(1), app.start_live()), 2500),
                   (lambda: (app.lvars["p_rf"][0].set("0"), app.apply_live()), 2500),
                   (tab(0), 400), (shot("live_0"), 300), (tab(2), 400), (shot("live_2"), 300),
                   (app.stop, 1500), (root.destroy, 100)]
    steps += after_scan
    root.after(800, run)


if __name__ == "__main__":
    main()
