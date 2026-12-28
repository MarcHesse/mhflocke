"""Freeze later, give weak servos their strength back, plain integral controller (Logbook #425).

    py -3.11 tests/test_after_effect.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 425
import glob
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import msgpack
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts')]


def train(*extra, steps=600):
    """(return code, output, training frames, body frames) of a short real run in a temporary folder"""
    with tempfile.TemporaryDirectory() as tmp:
        skip = shutil.ignore_patterns('v043_*', 'brain')
        shutil.copytree(os.path.join(ROOT, 'creatures', 'bittle'), os.path.join(tmp, 'creatures', 'bittle'), ignore=skip)
        cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'train_baby.py'), '--creature-name', 'bittle',
               '--neural-cpg', '--hardware-sensors', '--fresh', '--scene', 'flat', '--snn-substeps', '4',
               '--log-every', '50', '--steps', str(steps), '--steering-mode', 'stride', *extra]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=ROOT)
        r = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, encoding='utf-8', errors='replace')
        stats, body = [], []
        for path in glob.glob(os.path.join(tmp, 'creatures', 'bittle', 'v043_*', 'training_log.bin')):
            with open(path, 'rb') as f:
                f.read(7)
                f.seek(struct.unpack('<I', f.read(4))[0], 1)
                while len(h := f.read(13)) == 13:
                    d = msgpack.unpackb(f.read(struct.unpack('<dBI', h)[2]), raw=False, strict_map_key=False)
                    if isinstance(d, dict) and 'snn_weights_crc' in d:
                        stats.append(d)
                    elif isinstance(d, dict) and 'yaw' in d:
                        body.append(d)
        return r.returncode, r.stdout + r.stderr, stats, body


def refused(text, *extra):
    rc, out, _, _ = train(*extra)
    assert rc != 0 and text in out, out[-1500:]


def test_freeze_later_learns_before_and_holds_after():
    zone = ('--cb-course', '--cb-course-rule', 'balanced', '--cb-course-gain', '30')
    rc, out, free, _ = train(*zone)
    assert rc == 0, out[-1500:]
    rc, out, held, _ = train(*zone, '--freeze-weights-at', '325')
    assert rc == 0, out[-1500:]
    assert 'FROZEN from step 325, verified' in out
    crc = lambda run: [(d['snn_weights_crc'], d['cb_weights_crc']) for d in run]
    n = sum(d['weights_frozen'] == 0 for d in held)
    assert 0 < n < len(held)
    assert crc(free)[:n] == crc(held)[:n] and len(set(crc(held)[:n])) > 1     # same learning before
    assert len(set(crc(held)[n:])) == 1                                       # nothing changes after
    assert len(set(crc(free)[n:])) > 1


def test_weak_servos_get_exactly_their_old_values_back():
    import train_baby
    m = SimpleNamespace(actuator_gainprm=np.full((8, 3), 0.7), actuator_biasprm=np.full((8, 3), 0.1))
    before = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
    done = []
    for i in (0, 4, 4):
        done.append({'type': 'servo_gain', 'actuator': i, 'kp_before': float(m.actuator_gainprm[i, 0]),
                     'biasprm_before': [float(x) for x in m.actuator_biasprm[i, :3]]})
        m.actuator_gainprm[i, 0] *= 0.3
        m.actuator_biasprm[i, :2] *= 0.3
    assert train_baby.restore_servo_gain(m, done) == 3
    assert np.array_equal(before[0], m.actuator_gainprm) and np.array_equal(before[1], m.actuator_biasprm)


def test_servo_strength_returns_in_a_real_run():
    weak = ('--servo-gain', '0:0.3', '--servo-gain', '1:0.3')
    rc, out, _, always = train(*weak)
    assert rc == 0, out[-1500:]
    rc, out, _, until = train(*weak, '--servo-gain-until', '300')
    assert rc == 0 and '2 servos back to full strength at step 300' in out, out[-1500:]
    a, b = ({d['step']: (d['x'], d['y'], d['yaw']) for d in r} for r in (always, until))
    assert all(a[s] == b[s] for s in a if s < 300)
    assert any(a[s] != b[s] for s in a if s > 310)


def test_integral_controller_removes_a_steady_turn_and_can_be_held():
    import train_baby
    for drift in (0.05, -0.05):
        c, yaw = train_baby.CourseIntegral(0.8), 0.0
        for _ in range(30000):
            yaw = drift + 0.12 * c.steer
            c.update(yaw, 0.002)
        assert abs(yaw) < 0.05 * abs(drift)
        c.held, kept = True, c.steer
        assert c.update(9.0, 0.002) == kept
    c = train_baby.CourseIntegral(0.8)
    for _ in range(3000):
        c.update(5.0, 0.002)
    assert c.steer == -0.6


def test_integral_controller_steers_in_a_real_run():
    rc, out, _, body = train('--course-integral', '0.8')
    assert rc == 0 and 'COURSE INTEGRAL' in out, out[-1500:]
    assert any(d['course_integral'] != 0.0 for d in body)


def test_contradicting_switches_are_refused():
    refused('would mean something else', '--freeze-weights', '--freeze-weights-at', '300')
    refused('needs --servo-gain', '--servo-gain-until', '300')
    refused('use one of them', '--course-integral', '0.8', '--cb-course')
    refused('outside the run', '--freeze-weights-at', '600')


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
