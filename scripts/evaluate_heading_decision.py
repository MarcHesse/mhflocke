"""
Heading-reward decision test (read-only)
========================================
29.11.2026, v0.8.4 default candidate, step 2 (logbook #360). The right side is weakened
(--servo-gain 0,1,4,5 x0.4), which gives a steady course drift. With
--heading-reward K the learning signal gets r = -K * e * w (goal-directed,
signed, immediate). The control run is the same with --heading-reward-sham
(random sign every step, same magnitude, no information).

RULE (fixed 29.11.2026 before the first decision run):
  Per seed, true run vs sham run of the same seed: the true run passes if its
  |course rate| in the LATE third is at most HALF of the sham run's.
  The test passes if this holds in ALL three seeds.

Modes
-----
  --calibrate <flog>      median |heading_reward| and |intrinsic_reward| from the
                          dense frames, to choose K BEFORE the decision runs
  <s42_true> <s42_sham> <s43_true> <s43_sham> <s44_true> <s44_sham>
                          apply the rule (course rate via analyze_course_drift)

Usage
-----
    py -3.11 scripts/evaluate_heading_decision.py --calibrate <flog>
    py -3.11 scripts/evaluate_heading_decision.py s42_t s42_s s43_t s43_s s44_t s44_s
"""

__version__ = "0.1.0"
__logbook__ = 368
__status__ = "neu"

import argparse
import importlib.util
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


def load_course_drift():
    path = os.path.join(HERE, "analyze_course_drift.py")
    spec = importlib.util.spec_from_file_location("analyze_course_drift", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def calibrate(path):
    hr, ir = [], []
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
            if not isinstance(d, dict):
                continue
            if "heading_reward" in d:
                hr.append(float(d["heading_reward"]))
            if "intrinsic_reward" in d:
                ir.append(float(d["intrinsic_reward"]))
    print(f"=== {path}")
    for name, v in (("heading_reward", hr), ("intrinsic_reward", ir)):
        if not v:
            print(f"  {name}: not in this log")
            continue
        a = np.abs(np.array(v))
        print(f"  |{name}|  n {len(a)}  median {np.median(a):.4f}  p95 {np.percentile(a, 95):.4f}  "
              f"max {a.max():.4f}  mean(signed) {np.mean(v):+.4f}")
    if hr and ir:
        base = np.median(np.abs(ir))
        print("  median ratio heading/intrinsic: "
              + (f"{np.median(np.abs(hr)) / base:.3f}" if base > 0 else "not defined, the intrinsic median is 0"))
        print("  Choose K so that this ratio is about 1 (K scales heading_reward linearly).")


def decide(paths, window, skip):
    if len(paths) != 6:
        sys.exit("need 6 FLOGs: s42_true s42_sham s43_true s43_sham s44_true s44_sham")
    cd = load_course_drift()
    ok_all = True
    print("Course rate (deg/s), late third: true vs sham per seed")
    for i, seed in enumerate((42, 43, 44)):
        t = cd.report(paths[2 * i], window, skip)
        s = cd.report(paths[2 * i + 1], window, skip)
        if t is None or s is None:
            sys.exit("missing course data")
        lt, ls = abs(t["late"]), abs(s["late"])
        ratio = lt / ls if ls > 1e-9 else float("inf")
        ok = lt <= 0.5 * ls
        ok_all &= ok
        print(f"  seed {seed}: true late {t['late']:+.3f}  sham late {s['late']:+.3f}  "
              f"ratio {ratio:.2f}  -> {'pass' if ok else 'fail'}")
    print()
    print("RESULT:", "PASS" if ok_all else "FAIL",
          "(rule: |true late| <= 0.5 x |sham late| in all three seeds)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flogs", nargs="*")
    ap.add_argument("--calibrate", metavar="FLOG")
    ap.add_argument("--window", type=int, default=480)
    ap.add_argument("--skip", type=int, default=1000)
    args = ap.parse_args()
    if args.calibrate:
        calibrate(args.calibrate)
    else:
        decide(args.flogs, args.window, args.skip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
