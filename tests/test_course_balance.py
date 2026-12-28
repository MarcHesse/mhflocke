"""Balanced course zone and steering by stride length (Logbook #416, #421).

    py -3.11 tests/test_course_balance.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 416
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from src.body.opencat_controller import STAND_CTRL, OpenCatController
from src.brain.cerebellar_learning import CerebellarConfig, CerebellarLearning

N = 278                                        # granule cells of the Bittle network
RIGHT, LEFT = [0, 1, 4, 5], [2, 3, 6, 7]


def zone(rule='balanced', gain=30.0, seed=1):
    torch.manual_seed(seed)
    c = CerebellarConfig()
    c.course_zone, c.course_rule, c.course_gain = True, rule, gain
    assert hasattr(CerebellarConfig(), 'course_rule')
    return CerebellarLearning(None, 8, c)


def life(cb, drift, steps=40000, sign=1.0, per_unit=0.17):
    """Closed loop, 80 s: yaw rate = drift + effect of the steering command. Returns rates, steering."""
    phase = torch.rand(N, generator=torch.Generator().manual_seed(7)) * 2 * np.pi
    table = 0.002 * torch.cos(2 * np.pi * torch.arange(480).unsqueeze(1) / 480 - phase).clamp(min=0)
    steer, yaw, out = 0.0, np.empty(steps), np.empty(steps)
    for t in range(steps):
        yaw[t] = drift + per_unit * max(-0.6, min(0.6, steer))
        cb._step = t
        cb._update_course(table[t % 480], {'angular_velocity': [0.0, 0.0, sign * yaw[t]]})
        steer = out[t] = cb.get_course_steer()
    return yaw, out


def test_no_steering_before_learning_and_none_when_frozen():
    cb = zone()
    cb.freeze_weights()
    yaw, steer = life(cb, 0.07, 2000)
    assert np.all(steer == 0.0) and np.all(yaw == 0.07)
    cb.verify_frozen_weights()


def test_at_rest_the_climbing_fibre_fires_at_one_hertz_and_nothing_is_learned():
    cb = zone()
    spikes = np.zeros(2)
    pf = torch.full((N,), 0.0007)
    before = None
    for t in range(50000):                                   # 100 s
        cb._step = t
        cb._update_course(pf, {'angular_velocity': [0.0, 0.0, 0.0]})
        before = cb._course_w.clone() if before is None else before
        spikes += cb.stats['course_cf_left'], cb.stats['course_cf_right']
    assert np.all((spikes > 96) & (spikes < 104)), spikes    # per cell: 100 expected, 4 sigma
    change = float((cb._course_w - before).abs().max())
    assert change < 0.05, change                             # the weights range from 0 to 2


def test_a_steady_drift_disappears_in_both_directions():
    for drift in (0.07, -0.07):                              # 4 degrees per second
        yaw, steer = life(zone(), drift)
        late = yaw[-5000:].mean()
        assert abs(late) < 0.5 * abs(drift), (drift, late)
        assert np.sign(steer[-5000:].mean()) == -np.sign(drift)


def test_swapped_climbing_fibres_make_the_drift_worse():
    yaw, _ = life(zone(), 0.07, sign=-1.0)
    assert yaw[-5000:].mean() > 0.07


def test_unknown_rule_is_an_error():
    cb = zone(rule='balancd')
    try:
        cb._update_course(torch.zeros(N), {})
    except ValueError:
        return
    raise AssertionError('no error raised')


def cycle(mode, steer):
    c = OpenCatController(steering_mode=mode)
    c.set_gait('trot')
    c._maturation = 1.0
    dt = c.cycle_time / 480
    return np.array([STAND_CTRL + c.compute(dt, steering=steer) for _ in range(480)])


def test_stride_without_command_is_the_plain_gait():
    assert np.array_equal(cycle('stride', 0.0), cycle('gait_blend', 0.0))


def test_stride_makes_the_outer_steps_longer_and_keeps_the_posture():
    plain, left = cycle('stride', 0.0), cycle('stride', 0.3)
    ratio = np.ptp(left, axis=0) / np.ptp(plain, axis=0)
    assert np.allclose(ratio[RIGHT], 1.3) and np.allclose(ratio[LEFT], 0.7), ratio
    assert np.allclose(left.mean(axis=0), plain.mean(axis=0), atol=0.01)
    right = cycle('stride', -0.3)
    assert np.allclose(left + right, 2 * plain)


def test_stride_command_is_limited():
    assert np.array_equal(cycle('stride', 1.0), cycle('stride', 0.6))
    assert np.array_equal(cycle('stride', -1.0), cycle('stride', -0.6))


def train(*extra):
    with tempfile.TemporaryDirectory() as tmp:
        skip = shutil.ignore_patterns('v043_*', 'brain')
        shutil.copytree(os.path.join(ROOT, 'creatures', 'bittle'), os.path.join(tmp, 'creatures', 'bittle'), ignore=skip)
        cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'train_baby.py'), '--creature-name', 'bittle',
               '--neural-cpg', '--hardware-sensors', '--fresh', '--scene', 'flat', '--snn-substeps', '4',
               '--steps', '300', *extra]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=ROOT)
        r = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, encoding='utf-8', errors='replace')
        return r.returncode, r.stdout + r.stderr


def test_train_baby_runs_with_both_switches():
    rc, out = train('--steering-mode', 'stride', '--cb-course', '--cb-course-rule', 'balanced',
                    '--cb-course-gain', '30')
    assert rc == 0, out[-2000:]
    assert 'rule balanced' in out and 'Steering mode: stride' in out
    assert 'WARNING: --cb-course' not in out


def test_stride_with_backward_walking_is_refused():
    rc, out = train('--steering-mode', 'stride', '--imu-obstacle')
    assert rc != 0 and 'forward gaits only' in out, out[-2000:]


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_')]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            ok += 1
            print(f'ok      {name}')
        except (Exception, SystemExit) as e:
            print(f'FAILED  {name}: {type(e).__name__}: {str(e)[:300]}')
    print(f'{ok} of {len(tests)} passed')
    return 0 if ok == len(tests) else 1


if __name__ == '__main__':
    sys.exit(main())
