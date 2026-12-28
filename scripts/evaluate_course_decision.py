"""
Course zone decision test (read-only)
=====================================
29.11.2026, logbook #363/#364. Rates the BODY HEADING (yaw angle in the dense
frames), the quantity the robot can sense with its gyro, as decided on
29.11.2026 (#364). The path curvature from analyze_course_drift is printed as
well, for information only.

RULE (fixed 29.11.2026 before the first decision run):
  Per seed, course zone ON vs OFF of the same seed: ON passes if its
  |heading rate| in the LATE third is at most HALF of the OFF run's.
  The test passes if this holds in ALL three seeds.

Heading rate: slope of the unwrapped yaw angle over the control steps of a
third, in deg/s with 0.002 s per control step (time base checked 29.11.2026
with analyze_course_zone.py: 0.0017 s implied).

Usage
-----
    py -3.11 scripts/evaluate_course_decision.py s42_on s42_off s43_on s43_off s44_on s44_off
    py -3.11 scripts/evaluate_course_decision.py <flog>          (one run, no rule)
"""

__version__ = "0.1.0"
__logbook__ = 369
__status__ = "neu"

import argparse
import importlib.util
import math
import os
import struct
import sys

import numpy as np

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME_CREATURE = 0x04
DT = 0.002


def load_course_drift():
    path = os.path.join(HERE, "analyze_course_drift.py")
    spec = importlib.util.spec_from_file_location("analyze_course_drift", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_yaw(path):
    st, yaw = [], []
    with open(path, "rb") as f:
        if f.read(4) != b"FLOG":
            sys.exit(f"{path}: not a FLOG")
        f.read(3)
        mlen = struct.unpack("<I", f.read(4))[0]
        f.read(mlen)
        while True:
            h = f.read(13)
            if len(h) < 13:
                break
            _, ftype, n = struct.unpack("<dBI", h)
            payload = f.read(n)
            if ftype != FRAME_CREATURE:
                continue
            d = msgpack.unpackb(payload, raw=False, strict_map_key=False)
            if isinstance(d, dict) and "yaw" in d:
                st.append(int(d.get("step", len(st))))
                yaw.append(float(d["yaw"]))
    return np.array(st), np.array(yaw)


def thirds(path, skip, cd):
    st, yaw = read_yaw(path)
    keep = st >= skip
    st, yaw = st[keep], np.unwrap(yaw[keep])
    n = len(st)
    if n < 30:
        sys.exit(f"{path}: too few frames with yaw")
    cuts = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
    head = {}
    for name, (a, b) in zip(("early", "middle", "late"), cuts):
        slope = np.polyfit(st[a:b].astype(float) * DT, yaw[a:b], 1)[0]
        head[name] = math.degrees(slope)
    # Path curvature, information only
    cst, cxy, cdt, _ = cd.parse(path)
    ck = cst >= skip
    cst, cxy = cst[ck], cxy[ck]
    m = len(cst)
    pcuts = [(0, m // 3), (m // 3, 2 * m // 3), (2 * m // 3, m)]
    path_rate = {nm: cd.course_rate(cst, cxy, cdt, 480, a, b)[0]
                 for nm, (a, b) in zip(("early", "middle", "late"), pcuts)}
    return head, path_rate


def show(path, head, pr):
    print(f"=== {path}")
    print("  heading rate (body yaw) deg/s   early {early:+7.3f}  middle {middle:+7.3f}  late {late:+7.3f}".format(**head))
    print("  path course rate (info) deg/s   early {early:+7.3f}  middle {middle:+7.3f}  late {late:+7.3f}".format(**pr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flogs", nargs="+")
    ap.add_argument("--skip", type=int, default=1000)
    args = ap.parse_args()
    cd = load_course_drift()

    if len(args.flogs) == 1:
        h, p = thirds(args.flogs[0], args.skip, cd)
        show(args.flogs[0], h, p)
        return 0
    if len(args.flogs) != 6:
        sys.exit("need 1 FLOG, or 6: s42_on s42_off s43_on s43_off s44_on s44_off")

    ok_all = True
    rows = []
    for i, seed in enumerate((42, 43, 44)):
        h_on, p_on = thirds(args.flogs[2 * i], args.skip, cd)
        h_off, p_off = thirds(args.flogs[2 * i + 1], args.skip, cd)
        show(args.flogs[2 * i] + "  [ON]", h_on, p_on)
        show(args.flogs[2 * i + 1] + "  [OFF]", h_off, p_off)
        lon, loff = abs(h_on["late"]), abs(h_off["late"])
        ratio = lon / loff if loff > 1e-9 else float("inf")
        ok = lon <= 0.5 * loff
        ok_all &= ok
        rows.append((seed, h_on["late"], h_off["late"], ratio, ok))
    print("\nHeading rate, late third (deg/s): course zone ON vs OFF")
    for seed, a, b, r, ok in rows:
        print(f"  seed {seed}: ON {a:+.3f}  OFF {b:+.3f}  ratio {r:.2f}  -> {'pass' if ok else 'fail'}")
    print("\nRESULT:", "PASS" if ok_all else "FAIL",
          "(rule: |ON late| <= 0.5 x |OFF late| in all three seeds)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
