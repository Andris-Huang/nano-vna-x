"""List every VISA instrument the PC can see and ask each one for its identity.

Run with the qc environment:
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe check_instruments.py
"""
import pyvisa

# LAN instruments are not auto-discovered by NI-VISA, so list them here.
LAN_RESOURCES = [
    "TCPIP0::169.254.1.10::INSTR",  # Agilent E4438C ESG vector signal generator
    "TCPIP0::169.254.1.11::INSTR",  # Agilent N5181A MXG analog signal generator
    "TCPIP0::169.254.1.12::INSTR",  # Agilent N5181A MXG analog signal generator (2nd)
]


def main():
    try:
        rm = pyvisa.ResourceManager()  # NI-VISA (needs NI-VISA + NI-488.2 for GPIB)
    except (OSError, ValueError, pyvisa.errors.VisaIOError) as e:
        print(f"NI-VISA library not found ({e}); falling back to pyvisa-py (no GPIB on Windows).")
        rm = pyvisa.ResourceManager("@py")
    print("VISA backend:", rm.visalib)

    resources = list(rm.list_resources())
    resources += [r for r in LAN_RESOURCES if r not in resources]
    if not resources:
        print("No instruments found.")
        return

    for name in resources:
        try:
            with rm.open_resource(name, timeout=5000) as inst:
                idn = inst.query("*IDN?").strip()
        except Exception as e:  # instrument may not speak SCPI / may be busy
            idn = f"<no reply: {type(e).__name__}>"
        print(f"{name:30s} {idn}")


if __name__ == "__main__":
    main()
