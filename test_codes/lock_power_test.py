"""Does the harmonic-2 reference lock come back with a bit more RF power? (11/06/2026)

Shared-LO setup (.12 split to DUT + LO port, ESG .10 LO+offset at 2f + 25 kHz, +15 dBm).
At one frequency, for each RF power: set the power, park at f - 5 MHz, make the same
5 MHz step the sweep makes, then watch the SR830 for OBSERVE_S (same method as
lock_delay_test.watch). Powers go up and then back down to check for hysteresis.
The last entry (+10 dBm) is a control: 1.000 GHz locked there in the 11/06 run1 lock check.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe lock_power_test.py              # 1.000 GHz, +1..+3 dBm
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe lock_power_test.py 1.17e9 1 3 0.25
"""
import json
import math
import os
import sys
import time

import numpy as np

import sys as _sys
_sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", _d)
                 for _d in ("instruments", "plotting")]  # shared modules live in src/*/
import lock_delay_test as ldt
from heterodyne import DATA_DIR, HeterodyneSetup

ldt.OBSERVE_S = 2.0
CONTROL_DBM = 10.0


def main(freq=1.0e9, p_lo=1.0, p_hi=3.0, p_step=0.25):
    freq, p_lo, p_hi, p_step = float(freq), float(p_lo), float(p_hi), float(p_step)
    up = [round(p, 3) for p in np.arange(p_lo, p_hi + 1e-9, p_step)]
    powers = up + up[-2::-1] + [CONTROL_DBM]
    res = []
    with HeterodyneSetup(offset_hz=25e3, lo_offset_power_dbm=15.0, shared_lo=True, step_wait_s=0.2,
                         harmonic=2) as h:
        h.set_lockin(tc_s=0.003, slope_db_oct=24, sensitivity_V=0.005)
        h.set_rf_power(powers[0])
        h.set_frequency(freq - ldt.STEP_HZ, verify=True)
        print(f"harmonic 2, RF {freq/1e9:.4f} GHz (LO+offset {(2*freq+25e3)/1e9:.6f} GHz), "
              f"powers {powers[0]:+g}..{max(up):+g}..{powers[-2]:+g} dBm then {CONTROL_DBM:+g} control, "
              f"observe {ldt.OBSERVE_S:g} s each")
        try:
            h.outputs(True)
            time.sleep(1.0)
            for p in powers:
                h.set_rf_power(p)
                time.sleep(0.3)
                r, _ = ldt.watch(h, freq)
                r["rf_power_dBm"] = p
                res.append(r)
                tl = "never" if not math.isfinite(r["t_lock"]) else f"{r['t_lock']*1e3:5.0f} ms"
                extra = (f", hold {r['hold']*100:5.1f} %, R {r['R_end']*1e3:6.3f} mV ({20*np.log10(r['R_end']):6.1f} dBV)"
                         if math.isfinite(r["t_lock"]) and math.isfinite(r["R_end"]) else "")
                print(f"  RF {p:+6.2f} dBm: lock {tl}{extra}")
        finally:
            h.outputs(False)

    out_dir = os.path.join(DATA_DIR, "run1")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"lock_power_test_h2_{freq/1e9:.4f}GHz.json")
    with open(path, "w") as fh:
        json.dump(dict(freq_Hz=freq, harmonic=2, lo_offset_power_dBm=15.0, observe_s=ldt.OBSERVE_S,
                       results=res), fh, indent=1, default=float)
    print("saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:])
