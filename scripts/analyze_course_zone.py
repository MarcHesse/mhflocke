"""
Course zone over time (read-only)
=================================
29.11.2026, logbook #363. Shows how the cerebellar course zone behaves during a
run: the course error the climbing fibre sees (cb_course_err, normalised yaw
rate average, + = turning left), the steering command the zone sends to the
CPG (cb_course_steer, + = steer left), and the measured course rate from the
torso path (via analyze_course_drift), in ten equal slices of the run.

A working zone shows the steering command moving AGAINST the error (drift to
the right, err < 0 -> steer > 0) and the error shrinking over the slices.

Usage
-----
    py -3.11 scripts/analyze_course_zone.py <flog> [--slices 10]
"""

__version__ = "0.1.1"
# 0.1.1: time-base check. The yaw angle in the dense frames gives the heading
#        change per CONTROL STEP; the course error is the gyro yaw rate in
#        rad/s (average / course_scale). Their ratio is the real duration of
#        one control step. analyze_course_drift assumes 0.002 s (the physics
#        timestep); a different value would rescale every deg/s it reports.
__logbook__ = 370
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


def read(path):
    st, err, steer, yaw = [], [], [], []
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
            if not isinstance(d, dict) or not {"cb_course_steer", "cb_course_err"} <= d.keys():
                continue
            st.append(int(d.get("step", len(st))))
            err.append(float(d["cb_course_err"]))
            steer.append(float(d["cb_course_steer"]))
            yaw.append(float(d.get("yaw", float("nan"))))
    return np.array(st), np.array(err), np.array(steer), np.array(yaw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flog")
    ap.add_argument("--slices", type=int, default=10)
    ap.add_argument("--course-scale", type=float, default=0.1,
                    help="rad/s of a full course error (cerebellar config, default 0.1)")
    args = ap.parse_args()

    st, err, steer, yaw = read(args.flog)
    if len(st) == 0:
        sys.exit("no cb_course_steer and cb_course_err in this log (course zone off?)")
    cd = load_course_drift()
    cst, cxy, dt, _ = cd.parse(args.flog)

    n = len(st)
    k = max(1, n // args.slices)
    print(f"=== {args.flog}  ({n} dense frames with the course zone)")
    print(f"  {'steps':>13s} {'err mean':>9s} {'steer mean':>11s} {'steer min..max':>16s} {'course deg/s':>13s}")
    for i in range(args.slices):
        a, b = i * k, (n if i == args.slices - 1 else (i + 1) * k)
        if a >= n:
            break
        s0, s1 = st[a], st[b - 1]
        ia = int(np.searchsorted(cst, s0))
        ib = int(np.searchsorted(cst, s1, side="right"))
        rate = cd.course_rate(cst, cxy, dt, 480, ia, ib)[0] if ib - ia > 3 else float("nan")
        print(f"  {s0:6d}-{s1:6d} {err[a:b].mean():+9.3f} {steer[a:b].mean():+11.3f} "
              f"{steer[a:b].min():+7.3f}..{steer[a:b].max():+7.3f} {rate:+13.3f}")
    # Time-base check: heading change per control step (from the yaw angle)
    # against the gyro yaw rate in rad/s (from the course error).
    if np.isfinite(yaw).all() and len(yaw) > 10:
        yu = np.unwrap(yaw)
        rad_per_step = np.polyfit(st.astype(float), yu, 1)[0]
        gyro = float(err.mean()) * args.course_scale        # rad/s (err is clipped at +-1)
        print(f"\n  time base: heading change {rad_per_step:+.3e} rad per control step "
              f"(= {np.degrees(rad_per_step) / 0.002:+.2f} deg/s if one step were 0.002 s)")
        print(f"             gyro yaw rate (from course error) {gyro:+.4f} rad/s "
              f"(= {np.degrees(gyro):+.2f} deg/s)")
        if abs(gyro) > 1e-6 and np.sign(gyro) == np.sign(rad_per_step):
            print(f"             implied duration of one control step: {rad_per_step / gyro:.4f} s")
        else:
            print("             signs differ or gyro ~0: no time-base estimate")
        if np.abs(err).max() >= 0.999:
            print("             note: the course error hit its clip (+-1) -- gyro rate is a lower bound")
    corr = float(np.corrcoef(err, steer)[0, 1]) if np.std(err) > 1e-9 and np.std(steer) > 1e-9 else float("nan")
    print(f"\n  correlation err vs steer over the run: {corr:+.3f} "
          f"(negative = the zone steers against the error)")
    print("  err: + = turning left; steer: + = steering left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
