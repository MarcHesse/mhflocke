"""
Which joint change tilts the Bittle which way? (read-only, model only)
=====================================================================
11.10.2026, logbook #322 follow-up. CerebellarLearning's inferior olive maps
roll and pitch errors to joints by list position (leg < 2, leg % 2), written
for a different leg order and a body with abduction joints. Before a
Bittle-specific mapping is built, this script measures the mapping from the
model itself instead of guessing signs.

For each joint group it starts from the stand keyframe, holds the stand pose
for a settling time, then adds +delta (radians) to the ctrl of that group,
holds again, and reports the change in roll and pitch of the torso (degrees,
from the quaternion, same formula as extract_imu_from_mujoco):

  groups: knees right / left / front / rear, shoulders right / left /
          front / rear, and each single joint.

A row like "knees right +0.10 -> roll +2.3 deg, pitch -0.1 deg" says that
extending (positive ctrl) the right knees rolls the body positively. The
inferior olive then needs, for a positive roll error, the correction that
produces negative roll.

Bittle actuator order: 0 RF_sh, 1 RF_kn, 2 LF_sh, 3 LF_kn,
                       4 RR_sh, 5 RR_kn, 6 LR_sh, 7 LR_kn.

Usage
-----
    py -3.11 scripts/probe_joint_to_attitude.py
    py -3.11 scripts/probe_joint_to_attitude.py --delta 0.15 --settle 1500
"""

__version__ = "0.1.0"
__logbook__ = 356
__status__ = "neu"

import argparse
import math
import os
import sys

import mujoco
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(REPO, 'creatures', 'bittle', 'bittle.xml')

NAMES = ['RF_sh', 'RF_kn', 'LF_sh', 'LF_kn', 'RR_sh', 'RR_kn', 'LR_sh', 'LR_kn']
GROUPS = {
    'knees right':     [1, 5],
    'knees left':      [3, 7],
    'knees front':     [1, 3],
    'knees rear':      [5, 7],
    'shoulders right': [0, 4],
    'shoulders left':  [2, 6],
    'shoulders front': [0, 2],
    'shoulders rear':  [4, 6],
}


def attitude(data):
    w, x, y, z = data.qpos[3:7]
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


def settle(model, data, ctrl, steps):
    for _ in range(steps):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
    # average attitude over the last 200 steps for a steady value
    rs, ps = [], []
    for _ in range(200):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        r, p = attitude(data)
        rs.append(r)
        ps.append(p)
    return float(np.mean(rs)), float(np.mean(ps))


def trial(model, idx, delta, steps):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    base = np.array(data.ctrl, dtype=np.float64).copy()
    r0, p0 = settle(model, data, base, steps)
    ctrl = base.copy()
    for i in idx:
        ctrl[i] += delta
    r1, p1 = settle(model, data, ctrl, steps)
    return r1 - r0, p1 - p0, r0, p0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', type=float, default=0.10, help='ctrl change in radians')
    ap.add_argument('--settle', type=int, default=1500, help='physics steps per phase')
    ap.add_argument('--xml', type=str, default=XML)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    if model.nkey < 1:
        sys.exit('model has no keyframe')
    print(f'model {args.xml}')
    print(f'actuators {model.nu}, delta {args.delta:+.3f} rad on ctrl, settle {args.settle} steps per phase')
    _, _, r0, p0 = trial(model, [], 0.0, args.settle)
    print(f'stand attitude: roll {r0:+.2f} deg, pitch {p0:+.2f} deg')
    print()
    print(f'{"group":18s} {"joints":16s} {"d roll deg":>11s} {"d pitch deg":>12s}')
    for name, idx in GROUPS.items():
        dr, dp, _, _ = trial(model, idx, args.delta, args.settle)
        print(f'{name:18s} {",".join(NAMES[i] for i in idx):16s} {dr:+11.3f} {dp:+12.3f}')
    print()
    for i, nm in enumerate(NAMES):
        dr, dp, _, _ = trial(model, [i], args.delta, args.settle)
        print(f'{"single":18s} {nm:16s} {dr:+11.3f} {dp:+12.3f}')
    print()
    print('Positive ctrl on a group, and the sign of the resulting roll/pitch change,')
    print('is what the inferior olive mapping has to invert to correct an error.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
