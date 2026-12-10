"""bench_v2 2-D scan from the command line: P_RF (outer) x f_RF (inner), harmonics 1..N.
CH1 = phase reference mixer, CH2 = DUT mixer, CH3 = ZX47-40-S+ detector (DUT incident power).

Usage (from the project root):
    python test_codes/bench_v2_sweep.py                                  # defaults below
    python test_codes/bench_v2_sweep.py --pstart -13 --pstop -3 --npow 10 --fstart 2.4e9 --fstop 2.5e9 --nf 101
    python test_codes/bench_v2_sweep.py --npow 1 --pstart -3 --pstop -3 --name thru   # single power, thru
    python test_codes/bench_v2_sweep.py --replot data/12082026/bench_v2/dut_123456.npz

Defaults: 2.4-2.5 GHz x 101, P_RF -13..-3 dBm x 10, P_LO -3 dBm, IF offset 20 MHz, n = 1..3, scope preset on.
Engine and conventions: src/instruments/bench_v2_scan.py. GUI: test_codes/bench_v2_gui.py.
"""
import os as _os, sys as _sys  # shared modules live in src/instruments and src/plotting
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]
import argparse
from dataclasses import fields

from bench_v2_scan import ScanConfig, run_scan, plot_maps, load


def main():
    ap = argparse.ArgumentParser()
    d = ScanConfig()
    for f in fields(ScanConfig):
        v = getattr(d, f.name)
        if isinstance(v, bool):
            ap.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name, action="store_false")
        else:
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--replot", help="re-draw the maps of a saved .npz and exit")
    ap.add_argument("--snr-min", type=float, default=10.0)
    a = ap.parse_args()
    if a.replot:
        res, _ = load(a.replot)
        out = a.replot.replace(".npz", "") + ".png"
        plot_maps(res, out, snr_min=a.snr_min)
        print("saved", out)
        return
    cfg = ScanConfig(**{f.name: getattr(a, f.name) for f in fields(ScanConfig)})
    run_scan(cfg, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
