"""Live plot of SR830 lock-in amplitude (R) and phase (theta) versus time.

Run with the qc environment:
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe sr830_live.py
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe sr830_live.py --interval 0.2 --window 60 --csv run1.csv

Or from Python:
    from sr830_live import plot_sr830_live
    t, r, theta = plot_sr830_live(interval=0.1, window=30)

Close the plot window or press Ctrl+C to stop.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse
import csv
import time
from collections import deque

import matplotlib.pyplot as plt
import pyvisa


def open_sr830(resource="GPIB0::8::INSTR", timeout=2000):
    """Open the SR830 and configure it to answer over GPIB. Returns (rm, inst)."""
    rm = pyvisa.ResourceManager()
    inst = rm.open_resource(resource, timeout=timeout)
    inst.read_termination = "\n"
    inst.write_termination = "\n"
    inst.clear()  # flush replies left over from an interrupted run (seen 11/04/2026)
    inst.write("OUTX 1")  # send responses to the GPIB interface
    return rm, inst


def read_r_theta(inst):
    """Read R (V) and theta (deg) at the same instant via SNAP?."""
    r, th = (float(x) for x in inst.query("SNAP? 3,4").split(","))
    return r, th


def plot_sr830_live(resource="GPIB0::8::INSTR", interval=0.1, window=None,
                    csv_path=None, max_points=None):
    """Poll the SR830 and plot R (V) and theta (deg) continuously.

    resource   : VISA address of the lock-in.
    interval   : seconds between readings (GPIB round trip adds ~10-20 ms).
    window     : if set, only show the last `window` seconds on the plot
                 (all data is still returned / logged).
    csv_path   : if set, append every reading (time_s, R_V, theta_deg) to this file.
    max_points : cap on points kept in memory (None = unlimited).

    Returns (t, R, theta) as lists once the window is closed or Ctrl+C is pressed.
    """
    rm, inst = open_sr830(resource)

    t_all, r_all, th_all = (deque(maxlen=max_points) for _ in range(3))

    plt.ion()
    fig, (ax_r, ax_th) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    fig.canvas.manager.set_window_title(f"SR830 live - {resource}")
    (line_r,) = ax_r.plot([], [], color="tab:blue", lw=1.2)
    (line_th,) = ax_th.plot([], [], color="tab:orange", lw=1.2)
    ax_r.set_ylabel("Amplitude R (V)")
    ax_th.set_ylabel("Phase θ (deg)")
    ax_th.set_xlabel("Time (s)")
    for ax in (ax_r, ax_th):
        ax.grid(True, alpha=0.3)
    title = ax_r.set_title("R = --- V    θ = ---°")  # placeholder so tight_layout reserves room
    fig.tight_layout()
    plt.show(block=False)

    csv_file = writer = None
    if csv_path:
        csv_file = open(csv_path, "a", newline="")
        writer = csv.writer(csv_file)
        if csv_file.tell() == 0:
            writer.writerow(["time_s", "R_V", "theta_deg"])

    t0 = time.perf_counter()
    next_t = t0
    try:
        while plt.fignum_exists(fig.number):
            r, th = read_r_theta(inst)
            t = time.perf_counter() - t0
            t_all.append(t)
            r_all.append(r)
            th_all.append(th)
            if writer:
                writer.writerow([f"{t:.4f}", f"{r:.6e}", f"{th:.4f}"])

            line_r.set_data(t_all, r_all)
            line_th.set_data(t_all, th_all)
            for ax in (ax_r, ax_th):
                ax.relim()
                ax.autoscale_view()
            if window:
                ax_th.set_xlim(max(0.0, t - window), max(t, window))
            title.set_text(f"R = {r:.4e} V    θ = {th:+.2f}°")
            fig.canvas.draw_idle()

            next_t += interval
            plt.pause(max(0.001, next_t - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        if csv_file:
            csv_file.close()
        inst.close()
        rm.close()

    return list(t_all), list(r_all), list(th_all)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--resource", default="GPIB0::8::INSTR")
    p.add_argument("--interval", type=float, default=0.1, help="seconds between reads")
    p.add_argument("--window", type=float, default=None, help="seconds of history to show")
    p.add_argument("--csv", default=None, help="file to log readings to")
    a = p.parse_args()
    t, r, th = plot_sr830_live(a.resource, a.interval, a.window, a.csv)
    print(f"Collected {len(t)} points over {t[-1] if t else 0:.1f} s")
