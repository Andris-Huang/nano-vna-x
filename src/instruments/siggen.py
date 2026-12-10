"""Control the Agilent signal generators on the LAN switch.

    lo_offset : E4438C ESG  (TCPIP0::169.254.1.10::INSTR)  LO + offset, run at +10 dBm
    lo        : N5181A MXG  (TCPIP0::169.254.1.11::INSTR)  LO, run at +5 dBm
    rf        : N5181A MXG  (TCPIP0::169.254.1.12::INSTR)  RF, power capped to -30..+17 dBm

The old names still work: esg = lo_offset, mxg = lo, mxg2 = rf.
`gen` arguments take one name, a list of names, or "all".
For the coordinated heterodyne measurement use heterodyne.py.

Quick use (opens, sets, verifies and closes each time):
    from siggen import set_frequency, set_power, set_output
    set_frequency("rf", 1.5e9)         # Hz
    set_power("rf", -10)               # dBm
    set_frequency("all", 1e9)          # same value on every generator
    set_power(["lo", "rf"], -20)       # a subset
    set_output("lo", True)             # RF on

Keeping a connection open (faster for sweeps):
    from siggen import SignalGenerator
    with SignalGenerator("rf") as g:
        for f in (1e9, 1.1e9, 1.2e9):
            g.set_frequency(f)

Every set call reads the value back and checks the instrument's error queue,
and raises ValueError if the value is outside that generator's range.
Setting frequency or power never turns the RF output on; use set_output().
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import pyvisa

# Raw SCPI sockets (port 5025): ~0.3 ms per write / ~21 ms per query, versus
# ~21 / ~41 ms over VXI-11 (TCPIP0::<ip>::INSTR), which matters for sweeps.
GENERATORS = {
    "lo_offset": "TCPIP0::169.254.1.10::5025::SOCKET",  # E4438C s/n MY45091080: 100 kHz-6 GHz, -136..+20 dBm
    "lo": "TCPIP0::169.254.1.11::5025::SOCKET",         # N5181A s/n MY47070163: 100 kHz-3 GHz, -110..+17 dBm
    "rf": "TCPIP0::169.254.1.12::5025::SOCKET",         # N5181A s/n MY47070121: 100 kHz-3 GHz, -110..+17 dBm
}
ALIASES = {"esg": "lo_offset", "lo+offset": "lo_offset", "mxg": "lo", "mxg2": "rf"}

# Setup-specific power limits (dBm), applied on top of the instrument's own range.
POWER_LIMITS = {"rf": (-30.0, 17.0)}  # +5 -> +10 (split RF/LO) -> +15 (run1) -> +17 = instrument max (pad before DUT), 11/04/2026


class SignalGenerator:
    def __init__(self, name, timeout=5000):
        """name: 'lo_offset', 'lo', 'rf' (or esg/mxg/mxg2), or a full VISA resource string."""
        key = ALIASES.get(name.lower(), name.lower())
        self.name = key if key in GENERATORS else name
        self.resource = GENERATORS.get(key, name)
        self._rm = pyvisa.ResourceManager()
        self.inst = self._rm.open_resource(self.resource, timeout=timeout)
        if self.resource.upper().endswith("SOCKET"):
            self.inst.read_termination = self.inst.write_termination = "\n"
        self.idn = self.query("*IDN?")
        self.write("*CLS")  # clear stale errors so check_errors() only reports ours
        self.freq_min = float(self.query(":FREQ? MIN"))
        self.freq_max = float(self.query(":FREQ? MAX"))
        self.power_min = float(self.query(":POW? MIN"))
        self.power_max = float(self.query(":POW? MAX"))
        if self.name in POWER_LIMITS:
            lo, hi = POWER_LIMITS[self.name]
            self.power_min, self.power_max = max(self.power_min, lo), min(self.power_max, hi)

    # --- low level -----------------------------------------------------
    def write(self, cmd):
        self.inst.write(cmd)

    def query(self, cmd):
        return self.inst.query(cmd).strip()

    def check_errors(self):
        """Read the instrument error queue; raise RuntimeError if not empty."""
        errors = []
        for _ in range(20):
            err = self.query(":SYST:ERR?")
            if err.startswith(("+0", "0")):
                break
            errors.append(err)
        if errors:
            raise RuntimeError(f"{self.name}: " + "; ".join(errors))

    # --- frequency / power / output ------------------------------------
    def set_frequency(self, hz):
        """Set CW frequency in Hz. Returns the frequency read back from the instrument."""
        hz = float(hz)
        if not self.freq_min <= hz <= self.freq_max:
            raise ValueError(f"{self.name}: {hz:g} Hz outside {self.freq_min:g}-{self.freq_max:g} Hz")
        self.write(f":FREQ {hz:.6f} Hz")
        self.query("*OPC?")  # wait until the synthesizer has settled
        self.check_errors()
        return self.get_frequency()

    def get_frequency(self):
        return float(self.query(":FREQ?"))

    def set_power(self, dbm):
        """Set RF output power in dBm. Returns the power read back from the instrument."""
        dbm = float(dbm)
        if not self.power_min <= dbm <= self.power_max:
            raise ValueError(f"{self.name}: {dbm:g} dBm outside {self.power_min:g}..{self.power_max:g} dBm")
        self.write(f":POW {dbm:.3f} dBm")
        self.query("*OPC?")
        self.check_errors()
        return self.get_power()

    def get_power(self):
        return float(self.query(":POW?"))

    def set_output(self, on):
        """Turn the RF output on (True) or off (False). Returns the new state."""
        self.write(f":OUTP {'ON' if on else 'OFF'}")
        self.query("*OPC?")
        self.check_errors()
        return self.get_output()

    def get_output(self):
        return self.query(":OUTP?") in ("1", "ON")

    def status(self):
        return {"freq_Hz": self.get_frequency(), "power_dBm": self.get_power(),
                "rf_on": self.get_output()}

    # --- housekeeping ----------------------------------------------------
    def close(self):
        self.inst.close()
        self._rm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --- one-shot convenience functions ------------------------------------------
def _targets(gen):
    if isinstance(gen, (list, tuple)):
        return list(gen)
    return list(GENERATORS) if gen.lower() == "all" else [gen]


def _apply(gen, method, value):
    results = {}
    for name in _targets(gen):
        with SignalGenerator(name) as g:
            results[name] = getattr(g, method)(value)
    return results if len(results) > 1 or not isinstance(gen, str) or gen.lower() == "all"         else next(iter(results.values()))


def set_frequency(gen, hz):
    """Set frequency (Hz) on a name, list of names, or 'all'. Returns read-back value(s)."""
    return _apply(gen, "set_frequency", hz)


def set_power(gen, dbm):
    """Set power (dBm) on a name, list of names, or 'all'. Returns read-back value(s)."""
    return _apply(gen, "set_power", dbm)


def set_output(gen, on):
    """Turn RF output on/off on a name, list of names, or 'all'. Returns new state(s)."""
    return _apply(gen, "set_output", on)


def status(gen="all"):
    """Return {freq_Hz, power_dBm, rf_on} for a name, list of names, or 'all'."""
    out = {}
    for name in _targets(gen):
        with SignalGenerator(name) as g:
            out[name] = g.status()
    return out if len(out) > 1 or not isinstance(gen, str) or gen.lower() == "all"         else next(iter(out.values()))


if __name__ == "__main__":
    for name, st in status("all").items():
        print(f"{name}: {st['freq_Hz']:.6e} Hz, {st['power_dBm']:+.2f} dBm, "
              f"RF {'ON' if st['rf_on'] else 'off'}")
