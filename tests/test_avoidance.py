"""The robot learns to turn away before the reflex has to (Logbook #434, #435).

    py -3.11 tests/test_avoidance.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 434
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train

DT = 0.002
SENSOR = ('--head-sensor', '--lock-neck')
INPUT = SENSOR + ('--snn-io', 'hardware', '--snn-io-encoding', 'onoff', '--range-input')


def conditioning(paired, seed=1, trials=30):
    """Fibres carry the gait and, weakly, a warning; the reflex reports at its end.
    Returns the steering during the warning and in between, after learning."""
    from src.brain.avoidance_zone import AvoidanceZone
    rng = np.random.default_rng(seed)
    n = 278
    phase, tuned = rng.random(n) * 2 * np.pi, rng.random(n) < 0.15
    z = AvoidanceZone(n, DT, seed)
    zero = z.checksum()

    def walk(steps, warn=False, lesson=lambda k: False):
        out = []
        for k in range(steps):
            p = 0.0006 * (1 + np.cos(2 * np.pi * z.steps / 480 - phase)) + 0.0008 * tuned * warn
            out.append(z.update(p, lesson(k)))
        return float(np.mean(out[steps // 2:]))

    walk(3000)
    for _ in range(trials):
        late = rng.integers(0, 6500)
        walk(7000, lesson=lambda k: not paired and late <= k < late + 500)
        walk(1500, warn=True, lesson=lambda k: paired and k >= 1000)
    learned, z.frozen = z.checksum(), True
    free, warned = walk(3000), walk(1500, warn=True)
    return warned, free, zero != learned, learned == z.checksum()


def test_zone_turns_at_the_warning_and_not_in_between():
    for seed in (1, 2, 3):
        warned, free, changed, held = conditioning(True, seed)
        assert changed and held
        assert warned > 0.3 and abs(free) < 0.4 * warned, (warned, free)


def test_lessons_at_random_times_teach_no_turn_at_the_warning():
    got = [conditioning(False, seed)[0] for seed in (1, 2, 3)]
    assert np.mean(got) < 0.15, got


def test_new_zone_does_not_steer_and_hold_stops_learning():
    from src.brain.avoidance_zone import AvoidanceZone
    z = AvoidanceZone(50, DT, 0)
    rng, before = np.random.default_rng(0), z.checksum()
    assert all(z.update(rng.random(50) * 0.01, True, hold=True) == 0.0 for _ in range(500))
    assert z.checksum() == before


def test_range_channels_are_tuned_and_silent_without_an_echo():
    import torch
    from src.brain.snn_io import RANGE_CENTRES_M, add_range_channels
    for k, c in enumerate(RANGE_CENTRES_M):
        x = torch.zeros(30)
        add_range_channels(x, c, 19)
        assert int(x.argmax()) == 19 + k and abs(float(x[19 + k]) - 1) < 1e-6 and not x[:19].any() and not x[23:].any()
    x = torch.zeros(30)
    add_range_channels(x, 4.0, 19)
    assert float(x.max()) < 0.1


def scene():
    import mujoco
    from src.body.obstacle_course import inject_box
    model = mujoco.MjModel.from_xml_string(inject_box('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
      <worldbody><body pos="0 0 0.08"><freejoint/><geom type="box" size=".07 .04 .02" mass=".3"/></body></worldbody>
      </mujoco>'''))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return mujoco, model, data


def drive(teacher, turn, train=2, test=1):
    """A sliding block on the course, distance by ray. turn: yaw rate during an approach."""
    from src.body.obstacle_course import ObstacleCourse
    mujoco, model, data = scene()
    c = ObstacleCourse(model, data, DT, train, test, teacher, 5)
    lessons, geom = [], np.zeros(1, np.int32)
    for _ in range(200000):
        if c.done:
            break
        yaw = c._yaw()
        nose = data.qpos[:3] + 0.09 * np.array([np.cos(yaw), np.sin(yaw), 0])
        r = mujoco.mj_ray(model, data, nose, np.array([np.cos(yaw), np.sin(yaw), 0.0]), None, 1, 1, geom)
        lesson, _ = c.step(4.0 if r < 0 else min(r, 4.0), 0.5 if c.state == 'approach' else 0.0, False)
        lessons.append((c.trial, c.state, lesson))
        data.qvel[:] = 0
        data.qvel[0], data.qvel[1] = 0.2 * np.cos(yaw), 0.2 * np.sin(yaw)
        data.qvel[5] = turn if c.state == 'approach' else 0.0
        mujoco.mj_step(model, data)
    return c, lessons


def test_course_ends_in_the_reflex_when_nothing_turns_and_teaches_only_while_learning():
    c, lessons = drive('paired', 0.0)
    assert [r['outcome'] for r in c.lines] == ['reflex'] * 3 and [r['phase'] for r in c.lines] == ['train', 'train', 'test']
    assert {t for t, s, x in lessons if x} == {0, 1} and all(s == 'reflex' for t, s, x in lessons if x)
    c, late = drive('random', 0.0, train=6)
    assert any(x for _, _, x in late) and not any(x for t, _, x in late if t == 6)
    assert not all(s == 'reflex' for t, s, x in late if x)


def test_course_is_clean_when_the_robot_turns_away_early():
    c, lessons = drive('paired', 0.8)
    assert [r['outcome'] for r in c.lines] == ['clean'] * 3 and not any(x for _, _, x in lessons)
    assert c.lines[0]['steer_free'] == 0.0 and c.lines[0]['first_turn_m'] is not None


def test_the_moved_box_can_be_touched():
    from src.body.obstacle_course import ObstacleCourse
    mujoco, model, data = scene()
    c = ObstacleCourse(model, data, DT, 1, 0, 'paired', 1)
    c._place(0.1, 0.0, np.pi / 2)
    mujoco.mj_step(model, data)
    assert any(c.box in (k.geom1, k.geom2) for k in data.contact[:data.ncon])


def test_the_box_stands_where_it_is_put():
    from src.body.obstacle_course import ObstacleCourse
    mujoco, model, data = scene()
    c = ObstacleCourse(model, data, DT, 1, 0, 'paired', 1)
    see = lambda y: mujoco.mj_ray(model, data, np.array([0.09, y, 0.08]), np.array([1.0, 0, 0]), None, 1, 1, np.zeros(1, np.int32))
    c._place(0.84, 0.15, np.pi / 2)
    assert abs(see(0.0) - 0.70) < 0.001 and abs(see(0.39) - 0.70) < 0.001 and see(0.41) == -1
    c._place(0.84, 0.0, np.pi / 2 + 0.7)
    assert see(-0.15) > see(0.0) + 0.1 > see(0.15) + 0.2


def test_real_run_with_the_learning_zone():
    rc, out, _, body = train(*INPUT, '--obstacle-course', '1:1', '--avoid', 'learn', '--freeze-weights')
    assert rc == 0, out[-1500:]
    assert 'OBSTACLE COURSE: 1 approaches to learn, 1 to test, avoidance learn' in out
    assert '23i' in out and '0 of 2 approaches done, avoidance zone' in out, out[-1500:]
    assert all('avoid_steer' in d for d in body if d['step'] > 10)


def test_contradicting_switches_are_refused():
    for text, extra in (('--range-input needs', ('--range-input',)),
                        ('--obstacle-course needs', ('--obstacle-course', '3:1')),
                        ('needs TRAIN:TEST', (*SENSOR, '--obstacle-course', 'x')),
                        ('--avoid needs', ('--avoid', 'learn')),
                        ('needs --range-input', (*SENSOR, '--obstacle-course', '3:1', '--avoid', 'learn'))):
        rc, out, _, _ = train(*extra)
        assert rc != 0 and text in out, (text, out[-800:])


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_')]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            ok += 1
            print(f'ok      {name}', flush=True)
        except (Exception, SystemExit) as e:
            print(f'FAILED  {name}: {type(e).__name__}: {str(e)[-300:]}', flush=True)
    print(f'{ok} of {len(tests)} passed')
    return 0 if ok == len(tests) else 1


if __name__ == '__main__':
    sys.exit(main())
