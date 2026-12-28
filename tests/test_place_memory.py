"""The animal remembers what was where, expects it, is surprised, plans, and wakes up knowing (#445).

    py -3.11 tests/test_place_memory.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 445
import json
import math
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train
from test_action_centres import DT, SENSOR, Body


class Animal(Body):
    """The walking point of the centres' tests, with memory, eyes of 1 m to the front, a nose of 1 m."""
    def __init__(self, things=(), wall=None, memory=True, start=(0.0, 0.0, 0.0), load=None):
        super().__init__(things, wall)
        from src.brain.action_centres import ActionCentres
        if memory:
            from src.brain.place_memory import PlaceMemory
            self.b = ActionCentres(DT, 0, (), PlaceMemory())
        else:
            self.b = ActionCentres(DT, 0, ())
        if load:
            self.b.memory.load(load, self.b)
        self.x, self.y, self.yaw = start

    def senses(self):
        return [(n, k, a, d) for n, k, a, d in super().senses() if d < 1.0 and (k == 'scent' or abs(a) < 1.2)]


def saved(animal):
    p = os.path.join(tempfile.mkdtemp(), 'memory.json')
    animal.b.memory.save(p, animal.b)
    return p


def test_out_of_sight_is_not_out_of_mind():
    def after(memory):
        a = Animal([('a', 'object', 0.8, 0.0)], memory=memory)
        a.b.step([('a', 'object', 0.0, 0.8)], 4.0, 0.0, 0.7, 0.5)
        for _ in range(a.b.every):
            a.b.step([('a', 'object', 0.0, 0.8)], 4.0, 0.0, 0.7, 0.5)
        a.b.t += 300.0                                    # five minutes later, it did not look
        return a.b._wants(0.7, 0.5)
    assert 'a' in after(True) and 'a' not in after(False)


def test_a_missing_thing_and_a_new_one_are_surprises():
    a = Animal([('a', 'object', 0.6, 0.0), ('b', 'scent', -0.5, 0.3)]).run(150)
    assert set(a.reached) == {'a', 'b'} and not a.b.memory.surprises, (a.reached, a.b.memory.surprises)
    del a.things['a']
    a.x, a.y, a.yaw = a.b.x, a.b.y, a.b.yaw = 0.0, 0.0, 0.0
    a.run(8)
    assert [s[1:3] for s in a.b.memory.surprises] == [('missing', 'a')], a.b.memory.surprises
    assert 'a' not in a.b._wants(0.7, 0.5)
    a.things['c'] = ['object', a.x + 0.5 * math.cos(a.yaw), a.y + 0.5 * math.sin(a.yaw)]
    a.run(20)
    assert ('new', 'c') in [s[1:3] for s in a.b.memory.surprises] and 'c' in a.reached


def test_known_ground_becomes_worth_a_look_again():
    a = Animal().run(5)
    m = a.b.memory
    behind = m.cell(0.0, 0.0)
    m.seen[behind] = m.t
    fresh = m.stale(behind)
    m.t += 600
    assert fresh == 0.0 and m.stale(behind) > 0.85


def test_the_way_leads_around_what_is_solid():
    from src.brain.place_memory import PlaceMemory
    m = PlaceMemory()
    m.t = 1.0
    for i in range(-3, 12):
        for j in range(-8, 9):
            m._see((i, j))
    for j in range(-4, 5):
        m.solid[(4, j)] = [6.0, 1.0]
    m.plan(0.05, 0.05)
    straight = 0.9
    assert m.way(0.05, 0.05, 0.95, 0.05) > straight + 0.3
    x, y, path = 0.05, 0.05, []
    for _ in range(12):
        x, y = m.step_to(x, y, 0.95, 0.05)
        path.append((x, y))
        m.plan(x, y)
        if (x, y) == (0.95, 0.05):
            break
    assert path[-1] == (0.95, 0.05) and max(abs(p[1]) for p in path) > 0.45, path
    assert not any(m.is_solid(m.cell(*p)) for p in path)


def test_it_learns_to_like_what_is_fun():
    a = Animal([('ball', 'moving', 0.5, 0.0), ('a', 'object', 0.0, 0.5)])
    g = np.random.default_rng(0)
    for _ in range(150):
        a.run(1)
        if math.hypot(a.things['ball'][1] - a.x, a.things['ball'][2] - a.y) < 0.12:
            w = a.yaw + g.uniform(-1, 1)
            for _ in range(10):                           # it rolls while the animal looks
                a.things['ball'][1] += 0.03 * math.cos(w)
                a.things['ball'][2] += 0.03 * math.sin(w)
                a.run(0.1)
    like = a.b.memory.like
    assert like.get('moving', 0) > 1.3 * like.get('object', 9), like


def test_it_wakes_up_where_it_fell_asleep_and_knows_the_way():
    a = Animal([('a', 'object', 0.6, 0.0), ('b', 'scent', 0.0, 0.9)]).run(60)
    p = saved(a)
    b = Animal([(n, *v) for n, v in a.things.items()], start=(a.x, a.y, a.yaw), load=p)
    assert set(b.b.place) == {'a', 'b'} and b.b.memory.known == {'a', 'b'}
    b.run(60)
    assert b.b.memory.old is None and not [s for s in b.b.memory.surprises if s[1] == 'lost'], b.b.memory.surprises


def test_carried_away_it_is_lost_and_finds_itself_by_two_things():
    things = [('a', 'scent', 0.6, 0.0), ('b', 'scent', 0.2, 0.7), ('c', 'object', -1.6, 0.4)]
    a = Animal(things)
    for n, k, x, y in things:
        a.b.place[n], a.b.kind[n], a.b.novelty[n] = (x, y, 0.0), k, 0.0
    a.b.memory.t = 1.0
    b = Animal(things, start=(0.7, 0.6, 2.4), load=saved(a)).run(1)
    m = b.b.memory
    assert ('lost' in [s[1] for s in m.surprises]) and m.old is None and m.woke is not None, (m.surprises, m.woke)
    x, y, _ = b.b.place['c']                              # never sensed in this life
    c, s = math.cos(b.yaw - b.b.yaw), math.sin(b.yaw - b.b.yaw)
    dx, dy = x - b.b.x, y - b.b.y
    err = math.hypot(b.x + c * dx - s * dy + 1.6, b.y + s * dx + c * dy - 0.4)
    assert err < 0.15, err


def test_a_broken_memory_is_an_error_not_a_fresh_start():
    p = saved(Animal().run(2))
    for text, exc in (('{"version": "0.1.0", "t"', ValueError), (json.dumps(dict(version='9.0.0')), ValueError)):
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text)
        try:
            Animal(load=p)
        except exc:
            continue
        raise AssertionError(f'accepted: {text}')


def test_a_far_slanting_wall_does_not_hurt():
    a = Animal(wall=(1.3, 9.0), memory=False)
    a.yaw = a.b.yaw = 1.0
    for _ in range(round(8 / DT)):                        # walking on, turning ever so slightly away
        a.b.action, a.b.steer = 'walk', 0.0
        a.yaw += 0.012 * DT
        a.b.step([], a.echo(), 0.012, 0.7, 0.5)
        a.x += 0.045 * math.cos(a.yaw) * DT
        a.y += 0.045 * math.sin(a.yaw) * DT
    assert a.b.pains == 0, a.b.pains


def test_yard_exchanges_objects():
    import mujoco
    from src.body.play_yard import Yard
    y = Yard(3, 10.0)
    m = mujoco.MjModel.from_xml_string(y.inject('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
      <worldbody><body pos="0 0 0.08"><freejoint/><geom type="box" size=".07 .04 .02" mass=".3"/></body></worldbody>
      </mujoco>'''))
    d = mujoco.MjData(m)
    y.attach(m, d, 0.002)
    mujoco.mj_forward(m, d)
    for _ in range(10500):
        y.step('object0', 'walk')
    objects = {n for n, v in y.things.items() if v[0] == 'object'}
    assert len(y.things) == 10 and objects == {'object2', 'object3', 'object4'}, objects
    assert [e['gone'] for e in y.news] == ['object0', 'object1']


def test_switches_that_do_not_fit_are_refused():
    for text, extra in (('--centres-memory needs', (*SENSOR, '--centres-memory')),
                        ('--yard-renew needs', (*SENSOR, '--yard-renew', '60'))):
        rc, out, _, _ = train(*extra, steps=20)
        assert rc != 0 and text in out, (text, out[-800:])


def test_whole_body_lives_twice():
    p = os.path.join(tempfile.mkdtemp(), 'memory.json')
    rc, out, _, body = train(*SENSOR, '--centres', 'on', '--yard', '--yard-renew', '60', '--centres-memory', p)
    assert rc == 0 and 'nothing known yet' in out and 'Place memory:' in out, out[-1500:]
    assert body and all('centre_favourite' in d and d['centre_visit'] in (0, 1) for d in body if d['step'] > 10)
    known = len(json.load(open(p, encoding='utf-8'))['novelty'])
    rc, out, _, _ = train(*SENSOR, '--centres', 'on', '--yard', '--centres-memory', p)
    assert rc == 0 and f'PLACE MEMORY: {known} things of a former life' in out, out[-1500:]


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
