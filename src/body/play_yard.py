"""
MH-FLOCKE -- play yard: a place where something can be wanted
=============================================================
25.12.2026, logbook #440. Switch: train_baby --yard.

Three by three metres with walls, four boxes, six scent spots in one corner ("grass"), three
lifeless objects and a ball. Boxes and walls are solid. Scents and objects are places without a
body. The ball has no physics of its own: touched by the nose it rolls 0.35 m and stays in the yard.

senses() stands in for a nose and a camera, which the real Bittle does not have: scents within
1.2 m all around, objects and ball within 1.5 m, 70 degrees to each side and not behind a box.
Both are noisy: 5 percent in distance, 3 degrees in direction.
The yard also measures what happens; nothing of that reaches the animal.
"""
__version__ = "0.1.1"     # module version (MAJOR.MINOR.PATCH)
#   0.1.1 (25.12.2026): --yard-renew: every so many seconds one object is exchanged (#445)
__logbook__ = 440
__status__ = "neu"

import json
import math

import mujoco
import numpy as np

SIZE, OFF = 3.0, 0.45              # the robot starts OFF from two walls, at the origin of the world
H = 0.25                           # the sensor looks out at about 0.12 m
NOSE = 0.096


class Yard:
    SCENT_M, SIGHT_M, SIGHT_RAD = 1.2, 1.5, math.radians(70)
    TOUCH_M, ROLL_M, ROLL_S = 0.12, 0.35, 1.5

    def __init__(self, seed, renew=0.0):
        self.renew, self.renewed, self.news, self.geom = float(renew), 0, [], {}
        self.other = np.random.default_rng([int(seed), 445])         # where the new objects go
        self.rng = np.random.default_rng([int(seed), 441])
        self.nose = np.random.default_rng([int(seed), 442])          # noise of the senses
        for _ in range(10000):
            if self._lay():
                break
        else:
            raise RuntimeError('yard: no layout found')
        self.t, self.minute, self.roll, self.goal = 0.0, 0, None, None
        self.visits = {n: 0 for n in self.things}
        self.at, self.touching, self.free = set(), False, 1.0
        self.touch_s, self.bumps, self.kicks, self.trips, self.actions = 0.0, 0, 0, [], {}
        self.trip, self.track = None, []

    def _lay(self):
        r, lo, hi = self.rng, -OFF, SIZE - OFF
        grass = np.array([hi - 0.55, hi - 0.55])
        self.things = {f'scent{i}': ('scent', *(grass + 0.33 * np.array([math.cos(a), math.sin(a)]) * (0.5 + 0.5 * (i % 2))))
                       for i, a in enumerate(r.uniform(0, 1) + np.arange(6) * math.pi / 3)}
        spots = []
        for _ in range(200):
            p = r.uniform(lo + 0.35, hi - 0.35, 2)
            if np.linalg.norm(p) > 0.5 and np.linalg.norm(p - grass) > 0.75 and all(np.linalg.norm(p - q) > 0.7 for q in spots):
                spots.append(p)
            if len(spots) == 4:
                break
        if len(spots) < 4:
            return False
        for i, p in enumerate(spots):
            self.things['ball' if i == 3 else f'object{i}'] = ('moving' if i == 3 else 'object', *p)
        self.boxes = []
        keep = [np.zeros(2)] + [np.array(v[1:]) for v in self.things.values()]
        for _ in range(400):
            c, h = r.uniform(lo + 0.55, hi - 0.55, 2), r.uniform(0.10, 0.25, 2)
            if any((np.abs(p - c) < h + 0.27).all() for p in keep):
                continue
            if any((np.abs(c - q[:2]) < h + q[2:] + 0.42).all() for q in self.boxes):
                continue
            self.boxes.append(np.r_[c, h])
            if len(self.boxes) == 4:
                return True
        return False

    def inject(self, scene_xml):
        if scene_xml.count('</mujoco>') != 1:
            raise RuntimeError('yard: unexpected scene file')
        lo, hi, m = -OFF, SIZE - OFF, SIZE / 2 - OFF
        g = [(m, lo - .025, SIZE / 2, .025), (m, hi + .025, SIZE / 2, .025), (lo - .025, m, .025, SIZE / 2), (hi + .025, m, .025, SIZE / 2)]
        out = [f'<geom name="yard_wall{i}" type="box" size="{c} {d} {H / 2}" pos="{a} {b} {H / 2}" rgba=".6 .6 .6 1"/>' for i, (a, b, c, d) in enumerate(g)]
        out += [f'<geom name="yard_box{i}" type="box" size="{c} {d} {H / 2}" pos="{a} {b} {H / 2}" rgba=".55 .45 .35 1"/>' for i, (a, b, c, d) in enumerate(self.boxes)]
        look = dict(scent=('cylinder', '.03 .001', '.2 .6 .25 1', .001), object=('cylinder', '.04 .002', '.8 .5 .1 1', .002), moving=('sphere', '.03', '.85 .2 .2 1', .03))
        for n, (k, x, y) in self.things.items():
            t, s, c, z = look[k]
            out.append(f'<geom name="yard_{n}" type="{t}" size="{s}" pos="{x} {y} {z}" rgba="{c}" contype="0" conaffinity="0" group="3"/>')
        return scene_xml.replace('</mujoco>', '  <worldbody>\n    ' + '\n    '.join(out) + '\n  </worldbody>\n</mujoco>')

    def attach(self, model, data, dt):
        self.m, self.d, self.dt = model, data, float(dt)
        name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        self.solid = {g for g in range(model.ngeom) if name(g).startswith(('yard_wall', 'yard_box'))}
        self.robot = {g for g in range(model.ngeom) if model.geom_bodyid[g] > 0}
        self.ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'yard_ball')
        if len(self.solid) != 8 or self.ball < 0:
            raise RuntimeError('yard: the scene does not hold the yard')
        print('  YARD ' + json.dumps(dict(boxes=[[round(float(v), 3) for v in b] for b in self.boxes],
                                          things={n: [k, round(float(x), 3), round(float(y), 3)]
                                                  for n, (k, x, y) in self.things.items()})), flush=True)

    def _pose(self):
        w, x, y, z = self.d.qpos[3:7]
        return float(self.d.qpos[0]), float(self.d.qpos[1]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _blocked(self, x0, y0, x1, y1):
        for cx, cy, hx, hy in self.boxes:
            lo, hi = 0.0, 1.0
            for p, dd, c, h in ((x0, x1 - x0, cx, hx), (y0, y1 - y0, cy, hy)):
                if abs(dd) < 1e-9:
                    if abs(p - c) > h:
                        lo = 2.0
                    continue
                a, b = sorted(((c - h - p) / dd, (c + h - p) / dd))
                lo, hi = max(lo, a), min(hi, b)
            if lo <= hi:
                return True
        return False

    def senses(self):
        x, y, yaw = self._pose()
        out = []
        for n, (kind, a, b) in self.things.items():
            dist = math.hypot(a - x, b - y)
            bearing = (math.atan2(b - y, a - x) - yaw + math.pi) % (2 * math.pi) - math.pi
            if kind == 'scent':
                if dist > self.SCENT_M:
                    continue
            elif dist > self.SIGHT_M or (abs(bearing) > self.SIGHT_RAD and dist > 0.2) or self._blocked(x, y, a, b):
                continue
            out.append((n, kind, bearing + self.nose.normal(0, 0.05), dist * (1 + self.nose.normal(0, 0.05))))
        return out

    def step(self, target, action):
        """After the physics: the ball rolls, and everything is counted."""
        self.t += self.dt
        x, y, yaw = self._pose()
        nose = x + NOSE * math.cos(yaw), y + NOSE * math.sin(yaw)
        kind, bx, by = self.things['ball']
        if self.roll:
            (dx, dy), self.roll[1] = self.roll[0], self.roll[1] - self.dt
            self.things['ball'] = (kind, bx + dx * self.dt, by + dy * self.dt)
            self.m.geom_pos[self.ball][:2] = self.things['ball'][1:]
            if self.roll[1] <= 0:
                self.roll = None
        elif math.hypot(bx - nose[0], by - nose[1]) < self.TOUCH_M - 0.05:
            self.kicks += 1
            for a in yaw + np.r_[self.rng.normal(0, 0.5, 5), self.rng.uniform(-math.pi, math.pi, 40)]:
                ex, ey = bx + self.ROLL_M * math.cos(a), by + self.ROLL_M * math.sin(a)
                inside = -OFF + 0.2 < min(ex, ey) and max(ex, ey) < SIZE - OFF - 0.2
                if inside and not self._blocked(bx, by, ex, ey) and all((np.abs(np.array([ex, ey]) - q[:2]) > q[2:] + 0.15).any() for q in self.boxes):
                    self.roll = [(math.cos(a) * self.ROLL_M / self.ROLL_S, math.sin(a) * self.ROLL_M / self.ROLL_S), self.ROLL_S]
                    break
        at = {n for n, (_, a, b) in self.things.items() if math.hypot(a - x, b - y) < 0.18}
        for n in at - self.at:
            self.visits[n] += 1
            for e in self.news:
                if e['name'] == n and e['found_s'] is None:
                    e['found_s'] = round(self.t, 1)
        self.at = at
        touch = any((c.geom1 in self.solid and c.geom2 in self.robot) or (c.geom2 in self.solid and c.geom1 in self.robot)
                    for c in self.d.contact[:self.d.ncon])
        self.touch_s += touch * self.dt
        self.bumps += touch and self.free >= 0.5
        self.free = 0.0 if touch else self.free + self.dt
        self.actions[action] = self.actions.get(action, 0.0) + self.dt
        self._trip(target, x, y)
        if self.renew and self.t >= self.renew * (self.renewed + 1):
            self._exchange()
        if self.t >= len(self.track) + 60 * self.minute + 1:
            self.track.append([round(x, 2), round(y, 2)])
        if self.t >= 60.0 * (self.minute + 1):
            self.report()

    def _exchange(self):
        """The oldest object is taken away, one never met before lies somewhere else."""
        old = next(n for n, v in self.things.items() if v[0] == 'object')
        keep = [v[1:] for v in self.things.values()]
        for _ in range(5000):
            p = self.other.uniform(-OFF + 0.35, SIZE - OFF - 0.35, 2)
            if all((np.abs(p - q[:2]) > q[2:] + 0.27).any() for q in self.boxes) and \
                    all(math.hypot(p[0] - a, p[1] - b) > 0.5 for a, b in keep):
                break
        else:
            raise RuntimeError('yard: no place for a new object')
        new = f'object{3 + self.renewed}'
        self.renewed += 1
        del self.things[old], self.visits[old]
        self.things[new], self.visits[new] = ('object', float(p[0]), float(p[1])), 0
        g = self.geom.pop(old, None)
        if g is None:
            g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f'yard_{old}')
        self.geom[new] = g
        self.m.geom_pos[g][:2] = p
        self.news.append(dict(name=new, at_s=round(self.t, 1), gone=old, found_s=None))

    def _trip(self, target, x, y):
        """A way to a thing that lay behind a box when the animal chose it: did it get there?"""
        if target not in self.things:                    # it is after something that is no longer there
            target = None
        if self.trip and (target != self.trip['to'] or target in self.at):
            t = self.trip
            self.trips.append(dict(to=t['to'], behind_box=t['behind'], reached=t['to'] in self.at,
                                   seconds=round(self.t - t['start'], 1), bumps=self.bumps - t['bumps'], at_s=round(t['start'], 1)))
            self.trip = None
        if target and target not in self.at and self.trip is None:
            _, a, b = self.things[target]
            self.trip = dict(to=target, behind=self._blocked(x, y, a, b), start=self.t, bumps=self.bumps)
        elif self.trip and not self.trip['behind']:      # it can also get behind a box on the way
            _, a, b = self.things[target]
            self.trip['behind'] = self._blocked(x, y, a, b)

    def report(self):
        self.minute += 1
        print('  YARD ' + json.dumps(dict(
            minute=self.minute, touch_s=round(self.touch_s, 1), bumps=int(self.bumps), kicks=self.kicks,
            found=sum(v > 0 for v in self.visits.values()), visits=sum(self.visits.values()),
            actions={k: round(v, 1) for k, v in self.actions.items()}, trips=self.trips, track=self.track,
            **(dict(news=self.news) if self.renew else {}))), flush=True)
        self.trips, self.actions, self.track = [], {}, []
