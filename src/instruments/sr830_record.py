"""Record named SR830 amplitude/phase snapshots into a CSV file.

Run with the qc environment:
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe sr830_record.py
    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe sr830_record.py --csv data/11032026/other.csv

At the prompt, type a name and press Enter: the current R and theta are read
and saved as [name, amplitude, phase]. Re-using a name overwrites that row.
Type 'quit' (or press Ctrl+C) to exit.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import argparse
import csv
import os
from datetime import date

from sr830_live import open_sr830, read_r_theta

HEADER = ["name", "amplitude_V", "phase_deg"]
DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", date.today().strftime("%m%d%Y"), "measurements.csv",
)


def _load_rows(csv_path):
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[1:] if rows and rows[0] == HEADER else rows


def record_point(inst, name, csv_path=DEFAULT_CSV):
    """Read the current R and theta and save [name, R, theta] to csv_path.

    If `name` is already in the file its row is replaced in place;
    otherwise a new row is appended. Returns (R, theta, overwritten).
    """
    r, th = read_r_theta(inst)
    new_row = [name, f"{r:.6e}", f"{th:.4f}"]

    rows = _load_rows(csv_path)
    overwritten = False
    for i, row in enumerate(rows):
        if row and row[0] == name:
            rows[i] = new_row
            overwritten = True
            break
    if not overwritten:
        rows.append(new_row)

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as f:  # write to a temp file, then swap in
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    os.replace(tmp, csv_path)
    return r, th, overwritten


def record_loop(csv_path=DEFAULT_CSV, resource="GPIB0::8::INSTR"):
    """Keep prompting for names and recording a snapshot for each one."""
    rm, inst = open_sr830(resource)
    if not os.path.exists(csv_path):
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(HEADER)
    print(f"Recording to {csv_path}")
    print("Type a name and press Enter to save the current amplitude and phase ('quit' to exit).")
    try:
        while True:
            try:
                name = input("name> ").strip()
            except EOFError:
                break
            if not name:
                continue
            if name.lower() in ("quit", "exit"):
                break
            try:
                r, th, over = record_point(inst, name, csv_path)
            except Exception as e:
                print(f"  failed: {type(e).__name__}: {e}")
                continue
            tag = "overwrote" if over else "saved"
            print(f"  {tag} {name}: R = {r:.4e} V, phase = {th:+.2f} deg")
    except KeyboardInterrupt:
        print()
    finally:
        inst.close()
        rm.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--csv", default=DEFAULT_CSV, help="CSV file to write to")
    p.add_argument("--resource", default="GPIB0::8::INSTR")
    a = p.parse_args()
    record_loop(a.csv, a.resource)
