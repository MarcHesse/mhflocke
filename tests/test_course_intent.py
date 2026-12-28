"""The course zone tells turns it wants from turns that happen to it (Logbook #428).

    py -3.11 tests/test_course_intent.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 428
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from src.body.opencat_controller import OpenCatController
from test_after_effect import train
from test_course_balance import N, zone

import torch

PER_UNIT = 0.17
REFLEX = ('--head-sensor', '--lock-neck', '--imu-obstacle', '--ob-source', 'rangefinder', '--imu-ob-backup', '20',
          '--imu-ob-tumble', '100', '--imu-ob-reverse', 'inplace')
ZONE = ('--cb-course', '--cb-course-rule', 'balanced', '--cb-course-gain', '30')


def life(cb, drift, command, steps=40000, hold=lambda t: False):
    """Closed loop with a deliberate command on top. Returns the yaw rate and the zone's steering."""
    phase = torch.rand(N, generator=torch.Generator().manual_seed(7)) * 2 * np.pi
    table = 0.002 * torch.cos(2 * np.pi * torch.arange(480).unsqueeze(1) / 480 - phase).clamp(min=0)
    steer, yaw, out = 0.0, np.empty(steps), np.empty(steps)
    for t in range(steps):
        yaw[t] = drift + PER_UNIT * (steer + command)
        cb._step = t
        cb._update_course(table[t % 480], {'angular_velocity': [0.0, 0.0, yaw[t]], 'course_command': command,
                                           'course_hold': hold(t)})
        steer = out[t] = cb.get_course_steer()
    return yaw, out


def aware(k=PER_UNIT):
    cb = zone()
    assert cb.config.course_efference == 0.0
    cb.config.course_efference = k
    return cb


def test_without_expectation_a_wanted_turn_is_unlearned():
    assert zone().config.course_efference == 0.0          # the switch exists and is off
    yaw, _ = life(zone(), 0.0, 0.3)
    assert abs(yaw[-5000:].mean()) < 0.5 * PER_UNIT * 0.3


def test_with_expectation_a_wanted_turn_stays():
    for command in (0.3, -0.3):
        yaw, steer = life(aware(), 0.0, command)
        assert abs(yaw[-5000:].mean() / (PER_UNIT * command) - 1) < 0.1
        assert abs(steer[-5000:].mean()) < 0.05


def test_with_expectation_a_drift_still_disappears_during_a_wanted_turn():
    for drift in (0.05, -0.05):
        yaw, _ = life(aware(), drift, 0.2)
        assert abs(yaw[-5000:].mean() - PER_UNIT * 0.2) < 0.5 * abs(drift)


def test_on_hold_nothing_is_learned():
    cb = aware()
    life(cb, 0.07, 0.0, steps=3000)
    before = cb._course_w.clone()
    ema = cb.inferior_olive._course_yaw_ema
    life(cb, -0.5, 0.0, steps=2000, hold=lambda t: True)
    assert torch.equal(before, cb._course_w) and cb.inferior_olive._course_yaw_ema == ema


def cycle(mode, gait, steer):
    c = OpenCatController(steering_mode=mode)
    c.set_gait(gait)
    c._maturation = 1.0
    return np.array([c.compute(c.cycle_time / 200, steering=steer) for _ in range(200)])


def test_backing_up_and_turning_on_the_spot_use_the_turning_tables():
    for gait in ('bkF', 'vtF'):
        assert np.array_equal(cycle('stride', gait, 1.0), cycle('gait_blend', gait, 1.0))
        assert not np.array_equal(cycle('stride', gait, 1.0), cycle('stride', gait, 0.0))
    assert not np.array_equal(cycle('stride', 'trF', 0.5), cycle('gait_blend', 'trF', 0.5))


def test_runs_with_the_obstacle_reflex_of_the_arena():
    rc, out, _, body = train('--steering-constant', '0.2', *ZONE, '--cb-course-efference', '0.12', *REFLEX)
    assert rc == 0 and 'efference 0.12' in out, out[-1500:]
    walking = [d for d in body if d['step'] > 100 and not d['course_hold']]
    assert walking and all(abs(d['course_command'] - 0.2) < 0.31 for d in walking)
    assert any(abs(d['course_command']) > 0.0 for d in walking)


def test_contradicting_switches_are_refused():
    rc, out, _, _ = train('--cb-course-efference', '0.12')
    assert rc != 0 and 'needs --cb-course' in out, out[-1000:]
    rc, out, _, _ = train('--imu-obstacle', '--imu-ob-reverse', 'signed')
    assert rc != 0 and 'inplace, backgait or off' in out, out[-1000:]


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_')]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            ok += 1
            print(f'ok      {name}')
        except (Exception, SystemExit) as e:
            print(f'FAILED  {name}: {type(e).__name__}: {str(e)[-300:]}')
    print(f'{ok} of {len(tests)} passed')
    return 0 if ok == len(tests) else 1


if __name__ == '__main__':
    sys.exit(main())
