"""
Do the leg joints sit at their limits? (read-only)
==================================================
28.11.2026, v0.8.4 default candidate, step 1. The repairs make the SNN correction
up to five times larger (--snn-io-full-scale 0.2). Before they become defaults,
this checks that the larger correction does not drive joints into their limits.

From the dense frames (type 0x04, every 10 steps):
  - each leg joint angle (qpos via the model's joint addresses) against the
    joint range of the Bittle model; share of frames within EDGE of a limit
  - per-joint SNN correction rstdp_corr and cerebellar correction cb_corr
    (train_baby 0.8.9+): median, 95th percentile and maximum of |value|

RULE (fixed 28.11.2026 before the candidate runs were looked at):
  A joint counts as "at its limit" in a run if it is within 3 % of the range
  from either limit in more than 10 % of the dense frames. The candidate fails
  this part if any joint is at its limit in a candidate run but NOT in the
  reference run (old defaults), i.e. only new saturation counts.

Usage
-----
    py -3.11 scripts/check_joint_limits.py <flog> [<flog> ...]
    py -3.11 scripts/check_joint_limits.py --ref <reference_flog> <flog> [...]
"""

__version__ = "0.1.0"
__logbook__ = 359
__status__ = "neu"

import argparse
import json
import os
import struct
import sys

import numpy as np

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

try:
    import mujoco
except ImportError:
    sys.exit("mujoco not installed")

FRAME_CREATURE = 0x04
EDGE = 0.03          # fraction of the joint range counted as "at the limit"
LIMIT_SHARE = 0.10   # share of frames above which a joint is "at its limit"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CANDIDATES = ("creatures/bittle/scene_mhflocke.xml", "creatures/bittle/bittle.xml")
NAMES = ["RF_sh", "RF_kn", "LF_sh", "LF_kn", "RR_sh", "RR_kn", "LR_sh", "LR_kn"]


def load_model():
    for rel in MODEL_CANDIDATES:
        path = os.path.join(REPO, rel)
        if os.path.exists(path):
            return mujoco.MjModel.from_xml_path(path), rel
    sys.exit("Bittle model not found")


def actuator_joints(model):
    """(name, qpos address, low, high) per actuator, in actuator order."""
    out = []
    for a in range(model.nu):
        j = model.actuator_trnid[a, 0]
        adr = model.jnt_qposadr[j]
        lo, hi = model.jnt_range[j]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j{j}"
        out.append((name, int(adr), float(lo), float(hi)))
    return out


def read_dense(path):
    frames = []
    with open(path, "rb") as f:
        if f.read(4) != b"FLOG":
            sys.exit(f"{path}: not a FLOG file")
        f.read(3)
        meta_len = struct.unpack("<I", f.read(4))[0]
        f.read(meta_len)
        while True:
            head = f.read(13)
            if len(head) < 13:
                break
            _, ftype, n = struct.unpack("<dBI", head)
            payload = f.read(n)
            if ftype == FRAME_CREATURE:
                frames.append(msgpack.unpackb(payload, raw=False))
    return frames


def analyse(path, joints):
    frames = read_dense(path)
    if not frames:
        sys.exit(f"{path}: no dense frames")
    q = []
    for fr in frames:
        pos = fr.get("pos")
        if pos is None:
            continue
        q.append([pos[adr] for _, adr, _, _ in joints])
    if not q:
        sys.exit(f"{path}: NOT MEASURABLE, no joint positions in this log")
    q = np.array(q)
    res = {"frames": len(q), "joints": []}
    for i, (name, _, lo, hi) in enumerate(joints):
        span = hi - lo
        if span <= 0:
            res["joints"].append((name, float("nan"), False))
            continue
        near = (q[:, i] <= lo + EDGE * span) | (q[:, i] >= hi - EDGE * span)
        share = float(near.mean())
        res["joints"].append((name, share, share > LIMIT_SHARE))
    for key in ("rstdp_corr", "cb_corr"):
        vals = [fr[key] for fr in frames if isinstance(fr.get(key), (list, tuple)) and len(fr[key]) == len(joints)]
        if vals:
            a = np.abs(np.array(vals, dtype=float))
            res[key] = (np.median(a, axis=0), np.percentile(a, 95, axis=0), a.max(axis=0))
    return res


def report(path, res, joints):
    print(f"\n{path}  ({res['frames']} dense frames)")
    print(f"  {'joint':8s} {'range (rad)':>16s} {'at limit':>9s}")
    for (name, share, flag), (_, _, lo, hi) in zip(res["joints"], joints):
        mark = "  <-- AT LIMIT" if flag else ""
        print(f"  {name:8s} {lo:+7.2f}..{hi:+6.2f} {share * 100:8.1f}%{mark}")
    for key in ("rstdp_corr", "cb_corr"):
        if key in res:
            med, p95, mx = res[key]
            print(f"  |{key}| rad  median / p95 / max per joint:")
            for i, n in enumerate(NAMES[:len(med)]):
                print(f"    {n:6s} {med[i]:.4f} / {p95[i]:.4f} / {mx[i]:.4f}")
        else:
            print(f"  {key}: not in this log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flogs", nargs="+")
    ap.add_argument("--ref", help="reference FLOG (old defaults)")
    args = ap.parse_args()

    model, rel = load_model()
    joints = actuator_joints(model)
    print(f"model {rel}: {len(joints)} actuated joints; edge {EDGE * 100:.0f} % of range, "
          f"limit if > {LIMIT_SHARE * 100:.0f} % of frames")

    ref_flags = None
    if args.ref:
        ref = analyse(args.ref, joints)
        report(args.ref + "  [REFERENCE]", ref, joints)
        ref_flags = [flag for _, _, flag in ref["joints"]]

    new_sat = []
    for p in args.flogs:
        res = analyse(p, joints)
        report(p, res, joints)
        for i, (name, _, flag) in enumerate(res["joints"]):
            if flag and (ref_flags is None or not ref_flags[i]):
                new_sat.append((p, name))

    print()
    if args.ref is None:
        print("No reference given: joints at their limit are listed above; the rule needs --ref.")
    elif new_sat:
        print("RESULT: FAIL -- new saturation against the reference:")
        for p, name in new_sat:
            print(f"  {name} in {p}")
    else:
        print("RESULT: PASS -- no joint at its limit that is not also at its limit in the reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
