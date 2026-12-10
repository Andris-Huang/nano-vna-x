"""Heterodyne S11 measurement with three generators and the SR830 lock-in.

Roles (see siggen.py):
    rf        N5181A  .12   drives the DUT at f; power sweepable -30..+5 dBm
    lo        N5181A  .11   at f, fixed +5 dBm
    lo_offset E4438C  .10   at f + 25 kHz, fixed +10 dBm
The two mixer products at the 25 kHz offset go to the SR830: the reflected-RF
x LO+offset product into input A, LO x LO+offset into the external reference.
The lock-in then reports the amplitude and phase of the reflection relative to the LO.

Example (command line): 1-2 GHz frequency sweep at -10 dBm RF, saved to data/<date>/
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe heterodyne.py
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe heterodyne.py --start 1e9 --stop 2e9 --points 201 --rf-power -10

From Python:
    from heterodyne import HeterodyneSetup
    with HeterodyneSetup() as h:
        f, data = h.frequency_sweep(1e9, 2e9, 201, rf_power=-10)
        p, data = h.power_sweep(1.5e9, -30, 5, 36)

RF outputs are switched on for a sweep and off again afterwards (keep_on=True to leave them on).
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse
import csv
import math
import os
import time
from datetime import date, datetime

import matplotlib.pyplot as plt
import numpy as np

from siggen import SignalGenerator
from sr830_live import open_sr830

OFFSET_HZ = 25e3
LO_OFFSET_POWER_DBM = 10.0
LO_POWER_DBM = 5.0
RF_POWER_MIN_DBM, RF_POWER_MAX_DBM = -30.0, 17.0  # +10 (split RF/LO), +15 (run1), +17 = N5181A max (10 dB pad before DUT), 11/04

TC_S = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 30,
        100, 300, 1e3, 3e3, 1e4, 3e4]
SENS_V = [2e-9, 5e-9, 1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5,
          2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1,
          0.2, 0.5, 1.0]
SETTLE_TC = {0: 5, 1: 7, 2: 9, 3: 10}  # time constants to ~99% for 6/12/18/24 dB/oct
SLOPE_IDX = {6: 0, 12: 1, 18: 2, 24: 3}  # dB/oct -> OFSL index
# Generator retune transient seen by the lock-in (lockin_step_test.py, 11/03/2026, TC 3 ms):
# the IF/reference collapse for up to ~45 ms after the step command while the three
# synthesizers retune at slightly different times; total settling (phase < 1 deg,
# R < 1 %) took up to 76 ms = ~45 ms + 10 TC. The unlock flag did NOT fire for
# every large step, so a minimum dead time after the command is enforced as well.
GEN_SWITCH_S = 0.05
STEP_MARGIN_S = 0.02
FLAG_NAMES = {0: "input_overload", 1: "filter_overload", 2: "output_overload", 3: "ref_unlock"}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "data", date.today().strftime("%m%d%Y"))
FIELDS = ["freq_Hz", "rf_power_dBm", "X_V", "Y_V", "R_V", "R_dBV", "phase_deg",
          "ref_Hz", "wait_s", "flags",
          # after subtracting the RF-off background (LO leakage), if one was given
          "Xc_V", "Yc_V", "Rc_V", "Rc_dBV", "phase_c_deg",
          "sens_V"]  # lock-in full scale the point was read at (power_outer_sweep)
OVERLOAD_BITS = 0b111  # LIAS bits 0-2: input / filter / output overload (front-panel OVLD)


class HeterodyneSetup:
    """Timing per point (see _wait_settled):
      1. all three generators are retuned in parallel and *OPC? waits for each synthesizer;
         nothing is read until min_step_wait_s (= GEN_SWITCH_S + settle_s + margin,
         100 ms at TC 3 ms / 24 dB) has passed since the step command;
      2. poll the lock-in until the reference PLL reports no new unlock (relock);
      3. wait settle_s for the output filter (default: 99% step response for the
         current time constant and slope, e.g. 10 x 3 ms at 24 dB/oct);
      4. accept only if no unlock occurred during that window and the measured
         reference frequency is within ref_tol_hz of the offset; otherwise repeat
         from 2 until timeout, and record the point as NaN with a flag.
    Re-create the setup (or call refresh_lockin_settings) after changing the
    lock-in time constant, slope or sensitivity on the front panel.
    """

    def __init__(self, offset_hz=OFFSET_HZ, settle_s=None, ref_tol_hz=2000.0,
                 point_timeout_s=1.0, step_wait_s=None,
                 lo_power_dbm=LO_POWER_DBM, lo_offset_power_dbm=LO_OFFSET_POWER_DBM,
                 shared_lo=False, harmonic=1, data_dir=None):
        """shared_lo=True: the RF generator is split and also serves as the LO (setup
        from 11/04/2026); the separate LO generator is not opened or touched.
        step_wait_s: minimum time from a step command to the first reading.
        Default (None) = GEN_SWITCH_S + settle_s + margin (100 ms at TC 3 ms) which
        settles phase to < 1 deg and R to < 1 %; 0.4 s also covers the slow
        0.2-0.5 deg phase tail seen after >= 5 MHz steps (lockin_step_test.py).
        harmonic: LO+offset generator runs at harmonic*f + offset (harmonic mixing);
        1 = fundamental. data_dir: where sweeps are saved (default data/<date>/)."""
        self._step_wait_override = step_wait_s
        self.harmonic = int(harmonic)
        if self.harmonic < 1:
            raise ValueError("harmonic must be >= 1")
        self.data_dir = data_dir or DATA_DIR
        self.offset_hz = offset_hz
        self.ref_tol_hz = ref_tol_hz  # ESG timebase is free-running, so ref is ~0.2 ppm x f off 25 kHz
        self.point_timeout_s = point_timeout_s
        self._settle_override = settle_s
        self.rf = SignalGenerator("rf")
        self.shared_lo = shared_lo
        self.lo = None if shared_lo else SignalGenerator("lo")
        self.lo_offset = SignalGenerator("lo_offset")
        self.gens = tuple(g for g in (self.lo, self.lo_offset, self.rf) if g is not None)
        self._rm, self.lockin = open_sr830()

        # plain CW: master modulation switch off on every generator (the MXGs power up
        # with it on; no AM/FM/PM/pulse/IQ source was enabled, checked 11/04/2026)
        for g in self.gens:
            g.write(":OUTP:MOD OFF")
            g.query("*OPC?")
            g.check_errors()

        # fixed LO drive levels
        self.lo_offset.set_power(lo_offset_power_dbm)
        if self.lo is not None:
            self.lo.set_power(lo_power_dbm)

        self.refresh_lockin_settings()

    def refresh_lockin_settings(self):
        """Read time constant / slope / sensitivity and derive the per-point settle time."""
        self.tc_s = TC_S[int(self._q("OFLT?"))]
        slope = int(self._q("OFSL?"))
        self.sensitivity_V = SENS_V[int(self._q("SENS?"))]
        self.settle_s = (self._settle_override if self._settle_override is not None
                         else SETTLE_TC[slope] * self.tc_s)
        self.min_step_wait_s = (self._step_wait_override if self._step_wait_override is not None
                                else GEN_SWITCH_S + self.settle_s + STEP_MARGIN_S)

    # --- lock-in helpers ------------------------------------------------
    def _q(self, cmd):
        return self.lockin.query(cmd).strip()

    def _wait_settled(self):
        """Relock -> filter settle -> verify. Returns (status_bits, ref_Hz, ok, waited_s)."""
        t0 = getattr(self, "_t_step", None) or time.perf_counter()  # time of the step command
        t_end = t0 + self.point_timeout_s
        st, ref = 0, float("nan")
        dead = t0 + self.min_step_wait_s - time.perf_counter()
        if point_timeout_extra := max(0.0, self.min_step_wait_s - 0.1):
            t_end += point_timeout_extra
        if dead > 0:
            time.sleep(dead)  # retune transient may not raise the unlock flag
        while time.perf_counter() < t_end:
            # relock: LIAS? is latched and clears on read, so a clean read means
            # no unlock happened since the previous read (~one GPIB round trip)
            self._q("LIAS?")
            while int(self._q("LIAS?")) & 0b1000 and time.perf_counter() < t_end:
                pass
            time.sleep(self.settle_s)          # output filter settling after relock
            st = int(self._q("LIAS?"))         # anything that happened during the window
            ref = float(self._q("FREQ?"))
            if not st & 0b1000 and abs(ref - self.offset_hz) <= self.ref_tol_hz:
                return st, ref, True, time.perf_counter() - t0
        return st | 0b1000, ref, False, time.perf_counter() - t0

    def measure(self, n_avg=3):
        """Average n_avg simultaneous X/Y reads, at least one time constant apart.
        Returns dict with X, Y, R, R_dBV, phase, ref_Hz."""
        xs, ys, fr = [], [], []
        for i in range(n_avg):
            if i:
                time.sleep(self.tc_s)
            x, y, f = (float(v) for v in self._q("SNAP? 1,2,9").split(","))
            xs.append(x); ys.append(y); fr.append(f)
        x, y = sum(xs) / n_avg, sum(ys) / n_avg
        r = math.hypot(x, y)
        return {"X_V": x, "Y_V": y, "R_V": r,
                "R_dBV": 20 * math.log10(r) if r > 0 else float("-inf"),
                "phase_deg": math.degrees(math.atan2(y, x)), "ref_Hz": sum(fr) / n_avg}

    # --- generator control ----------------------------------------------
    def set_frequency(self, f_hz, verify=False):
        """RF and LO at f, LO+offset at harmonic*f + offset.

        All three commands are sent first so the synthesizers retune in parallel
        (keeps the reference glitch short), then *OPC? waits for each to settle.
        verify=True also reads back each frequency and checks error queues (slower).
        """
        targets = tuple((g, f) for g, f in ((self.lo, f_hz), (self.lo_offset, self.harmonic * f_hz + self.offset_hz),
                                            (self.rf, f_hz)) if g is not None)
        for g, f in targets:
            if not g.freq_min <= f <= g.freq_max:
                raise ValueError(f"{g.name}: {f:g} Hz outside {g.freq_min:g}-{g.freq_max:g} Hz")
        for g, f in targets:
            g.write(f":FREQ {f:.6f} Hz")
        self._t_step = time.perf_counter()
        for g, _ in targets:
            g.query("*OPC?")
        if verify:
            for g, f in targets:
                g.check_errors()
                if abs(g.get_frequency() - f) > 0.5:
                    raise RuntimeError(f"{g.name}: frequency read back {g.get_frequency()} != {f}")

    def check_generator_errors(self):
        """Warn about anything left in the generators' error queues."""
        for g in self.gens:
            try:
                g.check_errors()
            except RuntimeError as e:
                print("warning:", e)

    def set_rf_power(self, dbm):
        if not RF_POWER_MIN_DBM <= dbm <= RF_POWER_MAX_DBM:
            raise ValueError(f"RF power {dbm} dBm outside {RF_POWER_MIN_DBM}..{RF_POWER_MAX_DBM} dBm")
        self._t_step = time.perf_counter()
        return self.rf.set_power(dbm)

    def outputs(self, on):
        # LOs first when turning on (reference before signal); RF first when turning off
        order = self.gens if on else self.gens[::-1]
        for g in order:
            g.set_output(on)

    # --- sweeps -----------------------------------------------------------
    def _point(self, n_avg):
        st, ref, ok, waited = self._wait_settled()
        if ok:
            m = self.measure(n_avg)
            st |= int(self._q("LIAS?"))  # events during the reads themselves
        else:
            nan = float("nan")
            m = {"X_V": nan, "Y_V": nan, "R_V": nan, "R_dBV": nan, "phase_deg": nan, "ref_Hz": ref}
        flags = [n for b, n in FLAG_NAMES.items() if st >> b & 1]
        if ok and abs(m["ref_Hz"] - self.offset_hz) > self.ref_tol_hz:
            flags.append("ref_freq")
        m["flags"] = "|".join(flags)
        m["wait_s"] = round(waited, 4)
        return m

    def frequency_sweep(self, start=1e9, stop=2e9, points=201, rf_power=-10.0,
                        n_avg=3, keep_on=False, save=True, plot=True, label="",
                        background=None, rf_on=True):
        """background: rows from background_sweep() at the same frequencies; the
        complex RF-off reading (LO leakage into the signal mixer) is subtracted
        point by point into the *c columns. rf_on=False measures with RF off."""
        freqs = np.linspace(start, stop, points)
        if background is not None:
            bf = np.array([float(r["freq_Hz"]) for r in background])
            if len(bf) != len(freqs) or not np.allclose(bf, freqs, atol=1.0):
                raise ValueError("background sweep frequencies do not match this sweep")
        self.set_rf_power(rf_power)
        self.set_frequency(freqs[0], verify=True)
        rows = []
        t0 = time.perf_counter()
        try:
            if rf_on:
                self.outputs(True)
            else:
                if self.lo is None:
                    raise ValueError("rf_on=False is meaningless with shared_lo: the RF is the LO")
                self.rf.set_output(False)
                self.lo.set_output(True)
                self.lo_offset.set_output(True)
            for i, f in enumerate(freqs):
                self.set_frequency(f)
                m = self._point(n_avg)
                row = {"freq_Hz": f, "rf_power_dBm": rf_power if rf_on else float("nan"), **m}
                if background is not None:
                    row.update(subtract_background(row, background[i]))
                rows.append(row)
        finally:
            if not keep_on:
                self.outputs(False)
        self._timing_report(rows, t0)
        rf_tag = f"rf{rf_power:+g}dBm" if rf_on else "rfoff"
        tag = f"freqsweep_{start/1e9:g}-{stop/1e9:g}GHz_{rf_tag}"
        return freqs, self._finish(rows, tag, "freq", save, plot, label)

    def freq_power_sweep(self, start=1e9, stop=2e9, points=201, powers=(-10.0,), n_avg=3,
                         keep_on=False, save=True, label="", background=None, progress=True):
        """Frequency outer loop, RF power inner loop: at each frequency every power in
        `powers` is measured (in the given order) before moving to the next frequency.
        LO+offset power stays fixed. Each power step gets the same minimum dead time as a
        frequency step (with shared_lo it also changes the LO drive).

        Saved as one CSV per power, in the same format as frequency_sweep, so existing
        analysis works unchanged. If interrupted (Ctrl+C or error), the points taken so
        far are saved with a '_partial' tag before the exception is re-raised.
        Returns (freqs, {power: rows}, {power: csv_path})."""
        freqs = np.linspace(start, stop, points)
        powers = [float(p) for p in powers]
        for p in powers:
            if not RF_POWER_MIN_DBM <= p <= RF_POWER_MAX_DBM:
                raise ValueError(f"RF power {p} dBm outside {RF_POWER_MIN_DBM}..{RF_POWER_MAX_DBM} dBm")
        if background is not None:
            bf = np.array([float(r["freq_Hz"]) for r in background])
            if len(bf) != len(freqs) or not np.allclose(bf, freqs, atol=1.0):
                raise ValueError("background sweep frequencies do not match this sweep")
        rows = {p: [] for p in powers}
        multi = len(powers) > 1
        bar = None
        if progress:
            from tqdm import tqdm
            bar = tqdm(total=len(freqs) * len(powers), unit="pt", dynamic_ncols=True,
                       desc=label or "sweep", smoothing=0.05)
        self.set_rf_power(powers[0])
        self.set_frequency(freqs[0], verify=True)
        t0 = time.perf_counter()
        done = False
        try:
            self.outputs(True)
            for i, f in enumerate(freqs):
                if multi or i == 0:
                    self.set_rf_power(powers[0])  # back to the first power before the frequency step
                self.set_frequency(f)
                for j, p in enumerate(powers):
                    if j:
                        self.set_rf_power(p)
                    m = self._point(n_avg)
                    row = {"freq_Hz": f, "rf_power_dBm": p, **m}
                    if background is not None:
                        row.update(subtract_background(row, background[i]))
                    rows[p].append(row)
                    if bar is not None:
                        bar.set_postfix_str(f"{f/1e9:.4f} GHz {p:+g} dBm"
                                            + (f" [{m['flags']}]" if m["flags"] else ""), refresh=False)
                        bar.update(1)
            done = True
        finally:
            if bar is not None:
                bar.close()
            try:
                if not keep_on:
                    self.outputs(False)
                self._timing_report([r for p in powers for r in rows[p]], t0)
            except Exception as e:  # still save the data if the instruments stopped answering
                print("warning: could not turn outputs off / read errors:", e)
            n = len(rows[powers[-1]])
            paths = {}
            for p in powers:
                if not rows[p]:
                    continue
                stop_f = rows[p][-1]["freq_Hz"]
                tag = f"freqsweep_{start/1e9:g}-{stop_f/1e9:g}GHz_rf{p:+g}dBm" + ("" if done else "_partial")
                self._finish(rows[p], tag, "freq", save, False, label)
                paths[p] = self.last_csv
            if not done:
                print(f"sweep interrupted after {n}/{len(freqs)} frequencies; partial data saved")
        return freqs, rows, paths

    def set_lockin(self, tc_s=None, slope_db_oct=None, sensitivity_V=None):
        """Set SR830 time constant / filter slope / sensitivity (None = leave), then
        re-derive the settle timing."""
        if tc_s is not None:
            self.lockin.write(f"OFLT {TC_S.index(min(TC_S, key=lambda v: abs(math.log(v / tc_s))))}")
        if slope_db_oct is not None:
            self.lockin.write(f"OFSL {SLOPE_IDX[int(slope_db_oct)]}")
        if sensitivity_V is not None:
            self.lockin.write(f"SENS {SENS_V.index(min(SENS_V, key=lambda v: abs(math.log(v / sensitivity_V))))}")
        self.refresh_lockin_settings()

    def check_lock(self, freqs, rf_power):
        """Quick reference-lock check before a run: at each frequency (RF on at rf_power)
        report whether the SR830 locks to the IF reference. Returns a list of
        (f_Hz, LO+offset Hz, locked, ref_Hz, R_V)."""
        out = []
        self.set_rf_power(rf_power)
        self.set_frequency(freqs[0], verify=True)
        try:
            self.outputs(True)
            for f in freqs:
                self.set_frequency(f)
                m = self._point(1)
                locked = "ref_" not in m["flags"]
                out.append((float(f), self.harmonic * float(f) + self.offset_hz, locked, m["ref_Hz"], m["R_V"]))
        finally:
            self.outputs(False)
        return out

    def autorange(self, start, stop, rf_power, points=21, headroom=2.0, bar=None):
        """Pick the lock-in sensitivity for a sweep: a coarse pre-scan at rf_power (use
        the highest power of the run) with the lock-in at 1 V full scale, then the
        smallest range with full scale >= headroom x the largest R seen (headroom 2 =
        max signal at <= 50 % of full scale). Points without reference lock are skipped.
        Sets the sensitivity and returns {"sensitivity_V", "max_R_V", "f_at_max_Hz", "n_valid"}."""
        self.set_lockin(sensitivity_V=1.0)
        freqs = np.linspace(start, stop, points)
        self.set_rf_power(rf_power)
        self.set_frequency(freqs[0], verify=True)
        rs = []
        try:
            self.outputs(True)
            for f in freqs:
                self.set_frequency(f)
                m = self._point(1)
                if bar is not None:
                    bar.update(1)
                if "ref_" not in m["flags"] and math.isfinite(m["R_V"]):
                    rs.append((m["R_V"], f))
        finally:
            self.outputs(False)
        if not rs:
            raise RuntimeError("auto-range: no locked point in the pre-scan; sensitivity left at 1 V")
        r_max, f_max = max(rs)
        need = headroom * r_max
        sens = next((s for s in SENS_V if s >= need), SENS_V[-1])
        if need > SENS_V[-1]:
            print(f"warning: auto-range: max R {r_max:.3g} V needs > 1 V full scale; using 1 V")
        self.set_lockin(sensitivity_V=sens)
        return {"sensitivity_V": self.sensitivity_V, "max_R_V": r_max, "f_at_max_Hz": float(f_max),
                "n_valid": len(rs), "points": points, "rf_power_dBm": rf_power, "headroom": headroom}

    def _point_ovld(self, n_avg, recover=True):
        """_point with overload (OVLD) recovery. If the reading carries an input/filter/
        output overload flag, it is first re-measured at the same range (rejects a
        one-off transient, e.g. from the frequency step); if the overload persists the
        sensitivity is raised one range at a time and the point re-measured, until it
        is clean or the range is 1 V. Each retry gets the full step dead time + settle.
        Returns (m, events) with m["sens_V"] = range of the final reading and events a
        list of (from_V, to_V) range changes."""
        m = self._point(n_avg)
        events = []
        if not recover or not self._ovld(m):
            m["sens_V"] = self.sensitivity_V
            return m, events
        self._t_step = time.perf_counter()
        m = self._point(n_avg)                        # same range: transient or real?
        while self._ovld(m) and self.sensitivity_V < SENS_V[-1]:
            old = self.sensitivity_V
            self.set_lockin(sensitivity_V=SENS_V[SENS_V.index(old) + 1])
            events.append((old, self.sensitivity_V))
            self._q("LIAS?")                          # clear the latch from the range change
            self._t_step = time.perf_counter()
            m = self._point(n_avg)
        m["sens_V"] = self.sensitivity_V
        return m, events

    @staticmethod
    def _ovld(m):
        return any(k in m["flags"] for k in ("input_overload", "filter_overload", "output_overload"))

    def power_outer_sweep(self, start=1e9, stop=2e9, points=201, powers=(-10.0,), n_avg=3,
                          label="", background=None, autorange=None, overload_recover=True,
                          progress=True, save=True, on_power_done=None, power_settle_s=0.0):
        """Power outer loop, frequency inner loop. For each RF power (LO+offset fixed):
          1. set the power; if autorange is a dict (kwargs for self.autorange, e.g.
             {"points": 21, "headroom": 1.5}) run the auto-range pre-scan at this power;
          2. sweep the frequency, recovering from OVLD per point (_point_ovld) if
             overload_recover; the range used is stored per point in the sens_V column;
          3. save one CSV per power (same format as frequency_sweep + sens_V).
        on_power_done(power, rows, csv_path, info) is called after each power is saved.
        If interrupted, the current power's points so far are saved as *_partial.csv
        (finished powers are already saved) and the exception is re-raised.
        Returns (freqs, {power: rows}, {power: csv}, {power: info}) where info has the
        auto-range result and the list of OVLD range changes."""
        freqs = np.linspace(start, stop, points)
        powers = [float(p) for p in powers]
        for p in powers:
            if not RF_POWER_MIN_DBM <= p <= RF_POWER_MAX_DBM:
                raise ValueError(f"RF power {p} dBm outside {RF_POWER_MIN_DBM}..{RF_POWER_MAX_DBM} dBm")
        if background is not None:
            bf = np.array([float(r["freq_Hz"]) for r in background])
            if len(bf) != len(freqs) or not np.allclose(bf, freqs, atol=1.0):
                raise ValueError("background sweep frequencies do not match this sweep")
        n_ar = int(autorange.get("points", 21)) if autorange else 0
        bar = None
        if progress:
            from tqdm import tqdm
            bar = tqdm(total=len(powers) * (points + n_ar), unit="pt", dynamic_ncols=True,
                       desc=label or "sweep", smoothing=0.05)
        say = bar.write if bar is not None else print
        all_rows, paths, infos = {}, {}, {}
        try:
            for k, p in enumerate(powers):
                info = {"autorange": None, "range_changes": []}
                infos[p] = info
                tag_p = f"[{k+1}/{len(powers)}] RF {p:+g} dBm"
                if autorange:
                    if bar is not None:
                        bar.set_postfix_str(f"{tag_p}: auto-range pre-scan", refresh=True)
                    ar = self.autorange(start, stop, p, bar=bar, **autorange)
                    info["autorange"] = ar
                    say(f"{tag_p}: auto-range max R {ar['max_R_V']*1e3:.1f} mV at {ar['f_at_max_Hz']/1e9:.3f} GHz "
                        f"({ar['n_valid']}/{ar['points']} locked) -> {self.sensitivity_V*1e3:g} mV full scale")
                else:
                    say(f"{tag_p}: lock-in full scale {self.sensitivity_V*1e3:g} mV")
                rows = []
                all_rows[p] = rows
                self.set_rf_power(p)
                self.set_frequency(freqs[0], verify=True)
                t0 = time.perf_counter()
                done = False
                try:
                    self.outputs(True)
                    if power_settle_s > 0:   # RF just switched on at a new power: slow settling tail
                        if bar is not None:
                            bar.set_postfix_str(f"{tag_p}: settling {power_settle_s:g} s after power change", refresh=True)
                        time.sleep(power_settle_s)
                    self._q("LIAS?")  # start with a clean status latch
                    for i, f in enumerate(freqs):
                        self.set_frequency(f)
                        m, ev = self._point_ovld(n_avg, recover=overload_recover)
                        for a, b in ev:
                            info["range_changes"].append({"freq_Hz": float(f), "from_V": a, "to_V": b})
                            say(f"{tag_p}: OVLD at {f/1e9:.4f} GHz -> full scale {a*1e3:g} -> {b*1e3:g} mV")
                        row = {"freq_Hz": f, "rf_power_dBm": p, **m}
                        if background is not None:
                            row.update(subtract_background(row, background[i]))
                        rows.append(row)
                        if bar is not None:
                            bar.set_postfix_str(f"{tag_p} {f/1e9:.4f} GHz {self.sensitivity_V*1e3:g} mV"
                                                + (f" [{m['flags']}]" if m["flags"] else ""), refresh=False)
                            bar.update(1)
                    done = True
                finally:
                    try:
                        self.outputs(False)
                        self._timing_report(rows, t0)
                    except Exception as e:  # still save the data if the instruments stopped answering
                        say(f"warning: could not turn outputs off / read errors: {e}")
                    if rows:
                        stop_f = rows[-1]["freq_Hz"]
                        tag = f"freqsweep_{start/1e9:g}-{stop_f/1e9:g}GHz_rf{p:+g}dBm" + ("" if done else "_partial")
                        self._finish(rows, tag, "freq", save, False, label)
                        paths[p] = self.last_csv
                    if not done:
                        say(f"interrupted at RF {p:+g} dBm after {len(rows)}/{len(freqs)} frequencies; partial data saved")
                if on_power_done is not None:
                    on_power_done(p, rows, paths.get(p), info)
        finally:
            if bar is not None:
                bar.close()
        return freqs, all_rows, paths, infos

    def background_sweep(self, start=1e9, stop=2e9, points=201, n_avg=3, save=True):
        """RF output off, both LOs on: measures the LO leakage that reaches the
        lock-in. It does not depend on the RF-LO phase state, so subtract it from
        RF-on sweeps (frequency_sweep(..., background=rows))."""
        return self.frequency_sweep(start, stop, points, n_avg=n_avg, save=save, plot=False,
                                    label="background", rf_on=False)

    def power_sweep(self, freq=1.5e9, start=RF_POWER_MIN_DBM, stop=RF_POWER_MAX_DBM,
                    points=36, n_avg=3, keep_on=False, save=True, plot=True, label=""):
        powers = np.linspace(start, stop, points)
        for p in (start, stop):
            if not RF_POWER_MIN_DBM <= p <= RF_POWER_MAX_DBM:
                raise ValueError(f"RF power {p} dBm outside {RF_POWER_MIN_DBM}..{RF_POWER_MAX_DBM} dBm")
        self.set_frequency(freq, verify=True)
        self.set_rf_power(start)
        rows = []
        t0 = time.perf_counter()
        try:
            self.outputs(True)
            for p in powers:
                self.set_rf_power(p)
                m = self._point(n_avg)
                rows.append({"freq_Hz": freq, "rf_power_dBm": p, **m})
        finally:
            if not keep_on:
                self.outputs(False)
        self._timing_report(rows, t0)
        tag = f"powersweep_{freq/1e9:g}GHz_{start:+g}to{stop:+g}dBm"
        return powers, self._finish(rows, tag, "power", save, plot, label)

    # --- output -----------------------------------------------------------
    def _timing_report(self, rows, t0):
        self.check_generator_errors()
        if rows:
            total = time.perf_counter() - t0
            waits = sorted(r["wait_s"] for r in rows)
            print(f"{len(rows)} points in {total:.1f} s ({total/len(rows)*1e3:.0f} ms/pt); "
                  f"lock-in wait median {waits[len(waits)//2]*1e3:.0f} ms, max {waits[-1]*1e3:.0f} ms "
                  f"(settle window {self.settle_s*1e3:.0f} ms)")

    def _finish(self, rows, tag, kind, save, plot, label=""):
        """label (e.g. "open", "short", "load", "dut") goes into the file name and plot title."""
        if label:
            tag = f"{label}_{tag}"
        flagged = [r for r in rows if r["flags"]]
        if flagged:
            kinds = sorted({k for r in flagged for k in r["flags"].split("|")})
            print(f"warning: {len(flagged)}/{len(rows)} points flagged: {', '.join(kinds)}")
        base = None
        if save:
            os.makedirs(self.data_dir, exist_ok=True)
            base = os.path.join(self.data_dir, f"s11_{tag}_{datetime.now():%H%M%S}")
            with open(base + ".csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            print("saved", base + ".csv")
        self.last_csv = base + ".csv" if base else None
        if plot:
            plot_sweep(rows, kind, base + ".png" if base else None, label=label)
        return rows

    def close(self):
        for g in self.gens:
            g.close()
        self.lockin.close()
        self._rm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def subtract_background(row, bg):
    """Complex subtraction of an RF-off background reading from an RF-on reading."""
    nan = float("nan")
    try:
        x, y = float(row["X_V"]) - float(bg["X_V"]), float(row["Y_V"]) - float(bg["Y_V"])
    except (TypeError, ValueError):
        x = y = nan
    if math.isnan(x) or math.isnan(y) or bg.get("flags"):
        return {"Xc_V": nan, "Yc_V": nan, "Rc_V": nan, "Rc_dBV": nan, "phase_c_deg": nan}
    r = math.hypot(x, y)
    return {"Xc_V": x, "Yc_V": y, "Rc_V": r, "Rc_dBV": 20 * math.log10(r) if r > 0 else nan,
            "phase_c_deg": math.degrees(math.atan2(y, x))}


def plot_sweep(rows, kind="freq", png_path=None, show=True, label=""):
    """Plot amplitude (dBV) and phase (deg) from a sweep's rows."""
    if kind == "freq":
        x = np.array([r["freq_Hz"] for r in rows]) / 1e9
        xlabel = "Frequency (GHz)"
        title = f"S11 (uncalibrated) - RF {rows[0]['rf_power_dBm']:+g} dBm"
    else:
        x = np.array([r["rf_power_dBm"] for r in rows])
        xlabel = "RF power (dBm)"
        title = f"S11 vs RF power (uncalibrated) - {rows[0]['freq_Hz']/1e9:g} GHz"
    corrected = all(isinstance(r.get("Rc_dBV"), float) for r in rows)
    amp = np.array([r["Rc_dBV" if corrected else "R_dBV"] for r in rows], float)
    ph = np.array([r["phase_c_deg" if corrected else "phase_deg"] for r in rows], float)
    if corrected:
        title += ", LO leakage subtracted"
    bad = np.array([bool(r["flags"]) for r in rows])
    # no lock, or locked to the wrong reference frequency: the reading is meaningless
    lost = np.isnan(amp) | np.array(["ref_" in r["flags"] for r in rows])
    amp, ph = np.where(lost, np.nan, amp), np.where(lost, np.nan, ph)

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    a1.plot(x, amp, color="tab:blue", lw=1.2)
    a2.plot(x, ph, ".", color="tab:orange", ms=3)
    if bad.any():
        if (bad & ~lost).any():  # e.g. overload during an otherwise valid reading
            a1.plot(x[bad & ~lost], amp[bad & ~lost], "x", color="red", label="lock-in flag")
            a2.plot(x[bad & ~lost], ph[bad & ~lost], "x", color="red")
        for xv in x[lost]:  # no valid reading (reference not locked): shade the column
            for a in (a1, a2):
                a.axvline(xv, color="red", alpha=0.25, lw=2)
        if lost.any():
            a1.plot([], [], color="red", alpha=0.4, lw=2, label="reference not locked (no data)")
        a1.legend(loc="best")
    a1.set_ylabel("Amplitude R (dBV)")
    a2.set_ylabel("Phase (deg)")
    a2.set_ylim(-180, 180)
    a2.set_yticks(range(-180, 181, 90))
    a2.set_xlabel(xlabel)
    a1.set_title(f"{label}: {title}" if label else title)
    for a in (a1, a2):
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    if png_path:
        fig.savefig(png_path, dpi=120)
        print("saved", png_path)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Heterodyne S11 frequency sweep")
    p.add_argument("--start", type=float, default=1e9)
    p.add_argument("--stop", type=float, default=2e9)
    p.add_argument("--points", type=int, default=201)
    p.add_argument("--rf-power", type=float, default=-10.0)
    p.add_argument("--n-avg", type=int, default=3)
    p.add_argument("--keep-on", action="store_true", help="leave RF outputs on afterwards")
    p.add_argument("--label", default="", help="what is connected, e.g. open / short / load")
    a = p.parse_args()
    with HeterodyneSetup() as h:
        print(f"settle {h.settle_s*1e3:.0f} ms/pt, lock-in sensitivity {h.sensitivity_V:g} V")
        h.frequency_sweep(a.start, a.stop, a.points, a.rf_power, a.n_avg, keep_on=a.keep_on,
                          label=a.label)


def load_sweep(csv_path):
    """Read a saved sweep CSV back into the row dicts used by plot_sweep."""
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in FIELDS:
            if k != "flags" and r.get(k, "") != "":
                r[k] = float(r[k])
    return rows
