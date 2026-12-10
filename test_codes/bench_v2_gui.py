"""bench_v2 scan GUI (VNA-style): set the frequency / power grid, start / stop a scan, watch the maps fill in.

    python test_codes/bench_v2_gui.py            # real instruments (E4438C .10, N5181A .12, DSO5014A)
    python test_codes/bench_v2_gui.py --demo     # simulated data, no instruments touched
    python test_codes/bench_v2_gui.py --load data/12082026/bench_v2/dut_pf_123456.npz   # open a saved scan

Left panel: scan setup (f start/stop/points, P_RF start/stop/points, P_LO, IF offset, harmonics, averages,
name). Start runs src/instruments/bench_v2_scan.run_scan in a worker thread; Stop finishes the current point,
turns both sources off and restores them. Right: amplitude (P(CH2) - P_det, dB) and phase (CH2 - CH1, deg)
maps per harmonic, x = f_RF, y = P_RF, redrawn every few points. Results are saved as by the CLI
(data/<date>/bench_v2/<name>_HHMMSS.npz/.png/_meta.json).
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse, queue, threading, time, traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import bench_v2_scan as S

FIELDS = [  # (key, label, unit, scale to ScanConfig units, type)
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
REDRAW_EVERY = 10   # points


def demo_scan(cfg, on_point=None, on_row=None, stop_event=None, log=print, **_):
    """Synthetic stand-in for run_scan (no instruments): delay-like phase, power-dependent harmonics."""
    res = S.Result(cfg)
    F, P = res.F, res.P
    log("DEMO: simulated data, no instruments")
    for i, p in enumerate(P):
        pin = p - 10.5
        for j, f in enumerate(F):
            if stop_event is not None and stop_event.is_set():
                log("stopped"); return res, None
            n = np.arange(1, cfg.nharm + 1)
            amp_dbm = -40 + (n * (pin + 15)) - 15 * (n - 1) + np.random.randn(cfg.nharm) * 0.3
            ph = -2 * np.pi * n * f * 4e-9 + 0.02 * n * (pin + 15) + np.random.randn(cfg.nharm) * 0.02
            res.ch1[i, j] = 0.05 / n
            res.ch2[i, j] = np.sqrt(2 * 50 * 10 ** ((amp_dbm - 30) / 10)) * np.exp(1j * ph) * res.ch1[i, j] / abs(res.ch1[i, j])
            res.pdet[i, j] = pin
            res.snr2[i, j] = amp_dbm + 95
            res.snr1[i, j] = 50
            time.sleep(0.004)
            if on_point:
                on_point(res, i, j)
        log(f"row {i+1}/{len(P)} P_RF {p:+.2f} dBm done")
        if on_row:
            on_row(res, i)
    log("done (demo, not saved)")
    return res, None


class App:
    def __init__(self, root, demo=False):
        self.root, self.demo = root, demo
        root.title("bench_v2 harmonic scan" + ("  [DEMO]" if demo else ""))
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.res = None
        self.last_draw = 0

        left = ttk.Frame(root, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        box = ttk.LabelFrame(left, text="Stimulus", padding=6)
        box.pack(fill=tk.X)
        d = S.ScanConfig()
        self.vars = {}
        for r, (k, lab, unit, sc, typ) in enumerate(FIELDS):
            ttk.Label(box, text=lab).grid(row=r, column=0, sticky="w", pady=1)
            v = tk.StringVar(value=f"{getattr(d, k) / sc:g}")
            ttk.Entry(box, textvariable=v, width=9, justify="right").grid(row=r, column=1, padx=4)
            ttk.Label(box, text=unit).grid(row=r, column=2, sticky="w")
            self.vars[k] = v
        r = len(FIELDS)
        ttk.Label(box, text="Name").grid(row=r, column=0, sticky="w", pady=1)
        self.name = tk.StringVar(value="dut")
        ttk.Entry(box, textvariable=self.name, width=9).grid(row=r, column=1, padx=4)
        self.scope_preset = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Apply scope preset", variable=self.scope_preset).grid(row=r + 1, column=0,
                                                                                         columnspan=3, sticky="w")
        self.summary = ttk.Label(box, text="", foreground="#555")
        self.summary.grid(row=r + 2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        for v in self.vars.values():
            v.trace_add("write", lambda *a: self.update_summary())
        self.update_summary()

        btns = ttk.Frame(left, padding=(0, 8))
        btns.pack(fill=tk.X)
        self.b_start = ttk.Button(btns, text="▶ Start scan", command=self.start)
        self.b_start.pack(fill=tk.X)
        self.b_stop = ttk.Button(btns, text="■ Stop (sources off)", command=self.stop, state=tk.DISABLED)
        self.b_stop.pack(fill=tk.X, pady=2)
        ttk.Button(btns, text="Open saved scan…", command=self.open_file).pack(fill=tk.X)

        disp = ttk.LabelFrame(left, text="Display", padding=6)
        disp.pack(fill=tk.X)
        self.view = tk.StringVar(value="both")
        for txt, val in (("Amplitude + phase", "both"), ("Amplitude", "amp"), ("Phase", "phase")):
            ttk.Radiobutton(disp, text=txt, value=val, variable=self.view, command=self.redraw).pack(anchor="w")
        f = ttk.Frame(disp)
        f.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(f, text="Phase SNR mask").pack(side=tk.LEFT)
        self.snr_min = tk.StringVar(value="10")
        ttk.Entry(f, textvariable=self.snr_min, width=5, justify="right").pack(side=tk.LEFT, padx=4)
        ttk.Label(f, text="dB").pack(side=tk.LEFT)
        ttk.Button(disp, text="Redraw", command=self.redraw).pack(fill=tk.X, pady=(4, 0))

        self.progress = ttk.Progressbar(left, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(10, 2))
        self.status = ttk.Label(left, text="idle", wraplength=230)
        self.status.pack(fill=tk.X)
        self.logbox = tk.Text(left, width=34, height=14, font=("Consolas", 8), wrap="word")
        self.logbox.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self.fig = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(200, self.poll)

    # ---------------------------------------------------------------- config
    def config(self):
        kw = {}
        for k, lab, unit, sc, typ in FIELDS:
            x = float(self.vars[k].get()) * sc
            kw[k] = int(round(x)) if typ is int else x
        name = "".join(ch for ch in self.name.get().strip() if ch.isalnum() or ch in "-_") or "scan"
        return S.ScanConfig(**kw, name=name, setup_scope=self.scope_preset.get())

    def update_summary(self):
        try:
            c = self.config()
            n = c.nf * c.npow
            step = (c.fstop - c.fstart) / max(c.nf - 1, 1) / 1e6
            pstep = (c.pstop - c.pstart) / max(c.npow - 1, 1)
            est = n * 1.05 * c.navg + c.npow * c.autorange_freqs * 1.0
            self.summary.config(text=f"{n} points: {step:g} MHz x {pstep:g} dB steps\n"
                                     f"LO {(c.fstart-c.offset)/1e9:.4f}-{(c.fstop-c.offset)/1e9:.4f} GHz, "
                                     f"~{est/60:.0f} min")
        except Exception:
            self.summary.config(text="(invalid entry)")

    # ---------------------------------------------------------------- run
    def start(self):
        try:
            cfg = self.config()
            cfg.check()
        except Exception as e:
            messagebox.showerror("Invalid setup", str(e))
            return
        if not self.demo and not messagebox.askokcancel(
                "Start scan", f"Turn on RF and LO and scan {cfg.npow} x {cfg.nf} points?\n"
                              f"P_RF {cfg.pstart:+g}..{cfg.pstop:+g} dBm, P_LO {cfg.p_lo:+g} dBm, "
                              f"{cfg.fstart/1e9:g}-{cfg.fstop/1e9:g} GHz"):
            return
        self.stop_event.clear()
        self.res, self.cfg, self.t0 = None, cfg, time.time()
        self.progress.config(maximum=cfg.nf * cfg.npow, value=0)
        self.b_start.config(state=tk.DISABLED)
        self.b_stop.config(state=tk.NORMAL)
        self.log(f"start {cfg.name}: {cfg.npow} x {cfg.nf}")
        fn = demo_scan if self.demo else S.run_scan

        def work():
            try:
                res, base = fn(cfg, on_point=lambda r, i, j: self.q.put(("point", r, i, j)),
                               on_row=lambda r, i: self.q.put(("row", r, i)),
                               stop_event=self.stop_event, log=lambda s: self.q.put(("log", s)))
                self.q.put(("done", res, base))
            except Exception as e:
                self.q.put(("log", "ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip()))
                self.q.put(("done", None, None))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.status.config(text="stopping after the current point…")

    def poll(self):
        redraw = False
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self.log(msg[1])
                elif kind == "point":
                    _, res, i, j = msg
                    self.res = res
                    k = i * len(res.F) + j + 1
                    self.progress.config(value=k)
                    el = time.time() - self.t0
                    eta = el / k * (len(res.F) * len(res.P) - k)
                    pd = res.pdet[i, j]
                    self.status.config(text=f"P_RF {res.P[i]:+.2f} dBm, f {res.F[j]/1e9:.4f} GHz  "
                                            f"({k}/{res.F.size*res.P.size})\nP_det {pd:+.1f} dBm, "
                                            f"H1 SNR {res.snr2[i, j, 0]:.0f} dB, ETA {eta/60:.1f} min")
                    if k - self.last_draw >= REDRAW_EVERY:
                        redraw = True
                elif kind == "row":
                    self.res = msg[1]
                    redraw = True
                elif kind == "done":
                    _, res, base = msg
                    if res is not None:
                        self.res = res
                    self.b_start.config(state=tk.NORMAL)
                    self.b_stop.config(state=tk.DISABLED)
                    self.status.config(text="finished" + (f": {base}" if base else ""))
                    redraw = True
        except queue.Empty:
            pass
        if redraw:
            self.redraw()
        self.root.after(200, self.poll)

    # ---------------------------------------------------------------- display
    def redraw(self):
        if self.res is None:
            return
        try:
            snr = float(self.snr_min.get())
        except ValueError:
            snr = 10.0
        which = {"both": ("amp", "phase"), "amp": ("amp",), "phase": ("phase",)}[self.view.get()]
        S.plot_maps(self.res, fig=self.fig, snr_min=snr, which=which)
        self.canvas.draw_idle()
        self.last_draw = int(self.progress["value"])

    def open_file(self, path=None):
        path = path or filedialog.askopenfilename(initialdir=os.path.join(S.ROOT, "data"),
                                                  filetypes=[("bench_v2 scan", "*.npz")])
        if not path:
            return
        self.res, meta = S.load(path)
        c = self.res.cfg
        for k, lab, unit, sc, typ in FIELDS:
            self.vars[k].set(f"{getattr(c, k) / sc:g}")
        self.name.set(c.name)
        self.status.config(text=f"loaded {os.path.basename(path)} ({meta.get('status', '?')})")
        self.redraw()

    def log(self, s):
        self.logbox.insert(tk.END, time.strftime("%H:%M:%S ") + s + "\n")
        self.logbox.see(tk.END)

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askokcancel("Scan running", "Stop the scan (sources off) and quit?"):
                return
            self.stop_event.set()
            self.worker.join(timeout=30)
        self.root.destroy()


import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="simulated data, no instruments")
    ap.add_argument("--load", help="open a saved .npz")
    ap.add_argument("--selftest", help="demo: run a small scan, save a window screenshot to this path, quit")
    a = ap.parse_args()
    root = tk.Tk()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{int(sw * 0.92)}x{int(sh * 0.85)}+{int(sw * 0.04)}+{int(sh * 0.03)}")
    app = App(root, demo=a.demo or bool(a.selftest))
    if a.load:
        app.open_file(a.load)
    if a.selftest:
        app.vars["nf"].set("41"); app.vars["npow"].set("6")
        root.after(500, app.start)

        def snap():
            if app.worker and app.worker.is_alive():
                root.after(500, snap); return
            root.update(); time.sleep(0.5); root.update()
            import ctypes
            from ctypes import wintypes
            from PIL import ImageGrab
            u32 = ctypes.windll.user32
            u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))   # physical pixels for this query
            rect = wintypes.RECT()
            u32.GetWindowRect(u32.GetParent(root.winfo_id()), ctypes.byref(rect))
            ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom), all_screens=True).save(a.selftest)
            root.destroy()
        root.after(1500, snap)
    root.mainloop()


if __name__ == "__main__":
    main()
