"""Drives, curiosity and fear get a place to go to (Logbook #439, #440).

    py -3.11 tests/test_action_centres.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 440
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train

DT = 0.02
SENSOR = ('--head-sensor', '--lock-neck', '--snn-io', 'hardware', '--snn-io-encoding', 'onoff')


class Body:
    """A point that walks as the Bittle was measured to. One wall across its way, or none."""
    def __init__(self, things=(), wall=None, without=(), seed=0):
        from src.brain.action_centres import ActionCentres
        self.b = ActionCentres(DT, seed, without)
        self.things, self.wall = {n: [k, x, y] for n, k, x, y in things}, wall
        self.x = self.y = self.yaw = self.rate = 0.0
        self.reached, self.log, self.touch = [], [], 0.0

    def senses(self):
        out = []
        for n, (k, x, y) in self.things.items():
            a = math.atan2(y - self.y, x - self.x) - self.yaw
            out.append((n, k, (a + math.pi) % (2 * math.pi) - math.pi, math.hypot(x - self.x, y - self.y)))
        return out

    def echo(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x, y = self.x + 0.09 * c, self.y + 0.09 * s
        if self.wall is None or c < 1e-6:
            return 4.0
        d = (self.wall[0] - x) / c
        return float(np.clip(d, 0.02, 4.0)) if abs(y + d * s) < self.wall[1] else 4.0

    def run(self, seconds):
        for _ in range(round(seconds / DT)):
            act, s = self.b.step(self.senses() if self.b.due else [], self.echo(), self.rate, 0.7, 0.5)
            v = {'walk': 0.045 - 0.017 * abs(s), 'turn': 0.0, 'back': -0.024, 'stay': 0.0}[act]
            self.rate = {'walk': 0.2, 'turn': 0.14, 'back': 0.0, 'stay': 0.0}[act] * s
            nx = self.x + v * math.cos(self.yaw) * DT
            stuck = self.wall is not None and abs(self.y) < self.wall[1] and self.x < self.wall[0] < nx + 0.096
            self.touch += stuck * DT
            if not stuck:
                self.x, self.y = nx, self.y + v * math.sin(self.yaw) * DT
            self.yaw += self.rate * DT
            for n in self.b.here:
                if n not in self.reached:
                    self.reached.append(n)
            self.log.append(act)
        return self


def test_it_goes_to_what_is_new_and_leaves_when_it_is_known():
    b = Body([('a', 'scent', 0.5, 0.4), ('b', 'object', -0.4, 0.3)]).run(120)
    assert set(b.reached) == {'a', 'b'}, b.reached
    assert 'stay' in b.log and b.b.target is None


def test_without_habituation_it_stays_with_the_first_thing():
    b = Body([('a', 'scent', 0.5, 0.4), ('b', 'object', -0.4, 0.3)], without=('habituation',)).run(120)
    assert len(b.reached) == 1


def test_without_curiosity_nothing_is_a_target():
    b = Body([('a', 'scent', 0.5, 0.4)], without=('curiosity',)).run(20)
    assert b.b.target is None and 'stay' not in b.log


def test_a_thing_that_moves_when_touched_stays_interesting_up_to_a_point():
    from src.brain.action_centres import ActionCentres

    def interest(moves, without=()):
        b, x = ActionCentres(DT, 0, without), 0.16
        for k in range(round(60 / DT)):
            if moves and k % 100 == 0:
                x = 0.28 - x
            b.step([('ball', 'moving', 0.0, x)] if b.due else [], 4.0, 0.0, 0.7, 0.5)
        return b.novelty['ball'], b.playful
    assert interest(True)[0] > 0.5 > interest(False)[0]
    assert interest(True)[1] < 0.5 and interest(True, ('play',))[0] < 0.5


def test_effort_without_effect_hurts_and_then_the_echo_is_feared():
    fresh = Body(wall=(0.45, 5.0))
    fresh.run(60)
    assert fresh.b.pains >= 1 and fresh.b.fear > 0 and 'back' in fresh.log
    free = Body().run(60)
    assert free.b.pains == 0 and free.b.fear == 0


def test_who_fears_the_echo_turns_before_the_wall():
    def contact(fear):
        b = Body([('a', 'scent', 1.1, 0.0)], wall=(0.55, 5.0))
        b.b.fear = fear
        return b.run(60).touch
    assert contact(1.0) < 0.2 * contact(0.0)


def test_with_fear_it_gets_around_the_wall_to_what_lies_behind():
    got = {}
    for name, without in (('all', ()), ('no fear', ('fear',))):
        b = Body([('a', 'scent', 1.1, 0.0)], wall=(0.55, 0.25), without=without)
        b.run(240)
        got[name] = 'a' in b.reached, b.touch
    assert got['all'][0] and got['all'][1] < 0.5 * got['no fear'][1], got


def test_when_everything_is_known_it_does_not_stay_at_the_wall():
    b = Body(wall=(0.6, 5.0))
    b.run(120)
    assert b.touch < 6 and math.hypot(b.x, b.y) > 0.8, (b.x, b.y, b.touch)
    late = b.log[len(b.log) // 2:]
    assert late.count('walk') > 0.5 * len(late)


def test_what_it_cannot_reach_frustrates_and_is_left_for_a_while():
    from src.brain.action_centres import ActionCentres

    def life(without=()):
        b, left = ActionCentres(DT, 0, without), None
        for k in range(round(130 / DT)):              # an echo ahead, a thing behind it, never any nearer
            b.x = b.y = b.yaw = 0.0
            b.step([('a', 'object', 0.0, 0.8)] if b.due else [], 0.2, 0.0, 0.7, 0.5)
            if left is None and k * DT > 1 and b.target is None:
                left = k * DT
        return b, left
    b, left = life()
    assert b.frustrations >= 2 and b.fear > 0.6 and 80 < left < 110, (b.frustrations, b.fear, left)
    b, left = life(('frustration',))
    assert b.frustrations == 0 and left is None


def test_yard_is_solid_reachable_and_the_ball_rolls():
    import mujoco
    from src.body.play_yard import OFF, SIZE, Yard
    for seed in range(8):
        y = Yard(seed)
        m = mujoco.MjModel.from_xml_string(y.inject('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
          <worldbody><body pos="0 0 0.08"><freejoint/><geom type="box" size=".07 .04 .02" mass=".3"/></body></worldbody>
          </mujoco>'''))
        d = mujoco.MjData(m)
        y.attach(m, d, 0.002)
        for n, (_, a, b) in y.things.items():
            assert -OFF + 0.17 < min(a, b) and max(a, b) < SIZE - OFF - 0.17
            assert all((np.abs(np.array([a, b]) - q[:2]) >= q[2:] + 0.27).any() for q in y.boxes)
        _, bx, by = y.things['ball']
        d.qpos[:2] = bx - 0.1, by
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            y.step(None, 'walk')
        assert y.kicks == 1 and abs(math.hypot(y.things['ball'][1] - bx, y.things['ball'][2] - by) - y.ROLL_M) < 0.01
        cx, cy, hx, hy = y.boxes[0]
        d.qpos[:2] = cx, cy
        mujoco.mj_forward(m, d)
        y.step(None, 'walk')
        assert y.touch_s > 0 and y.bumps == 1


def test_switches_that_do_not_fit_are_refused():
    for text, extra in (('--centres and --yard need', ('--centres', 'on')),
                        ('--centres and --yard need', ('--yard',)),
                        ('--centres-without needs', (*SENSOR, '--centres-without', 'fear')),
                        ('and the drives', (*SENSOR, '--centres', 'on', '--no-drives')),
                        ('unknown part', (*SENSOR, '--centres', 'on', '--centres-without', 'x'))):
        rc, out, _, _ = train(*extra, steps=20)
        assert rc != 0 and text in out, (text, out[-800:])


def test_whole_body_in_the_yard():
    rc, out, _, body = train(*SENSOR, '--centres', 'on', '--yard')
    assert rc == 0, out[-1500:]
    assert 'ACTION CENTRES' in out and 'PLAY YARD: 4 boxes, 10 things' in out and 'Action centres:' in out
    assert body and all(d['centre_action'] in ('walk', 'turn', 'back', 'stay') and len(d['centre_map']) == 36
                        for d in body if d['step'] > 10)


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
