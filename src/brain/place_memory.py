"""
MH-FLOCKE -- place memory: what was where, what to expect there, and which way leads to it
==========================================================================================
25.12.2026, logbook #445. Switch: train_baby --centres-memory [FILE], together with --centres on.

Without it the action centres forget a thing within minutes and never look at known ground again.
With it the animal has

    a map          cells of 0.10 m: when last seen, and whether something solid stands there. Built
                   only from its own steps, gyro and echo (place and boundary cells)
    things         kept with their place as long as nothing speaks against it; a ball is less certain
    expectation    what is remembered should be there when the animal looks. If it is missing, or
                   something new lies on well known ground, that is a surprise: look around, look closer
    checking up    ground not seen for a while becomes interesting again. With nothing else to do the
                   animal goes and looks what has changed
    planning       a wave from the body over the map gives the length of the way to every place and
                   the way itself, around what is known to be solid (replay before moving)
    liking         how rewarding a visit was, learned per kind of thing and per thing. No kind is
                   preferred from the start
    a second life  saved and loaded. The animal wakes up without knowing where it is; two things it
                   recognises are enough to lay the old map over the new one

Rate model, not spiking. Everything here is learned in the animal's life; nothing comes from the
simulation except what the senses deliver.
Biology: O'Keefe and Nadel (cognitive map), Olafsdottir et al. 2018 (replay and planning), Johnson et
al. 2012 (hippocampus and directed information foraging), Rescorla and Wagner (liking).
"""
__version__ = "0.1.1"     # module version (MAJOR.MINOR.PATCH)
__logbook__ = 445
__status__ = "neu"

import heapq
import json
import math
import os

import numpy as np

AROUND = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
NEVER = -1e9


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PlaceMemory:
    CELL = 0.10
    EYE_RAD, EYE_M, NOSE_M = math.radians(50), 1.0, 0.8     # where a remembered thing must be noticed
    MISSING_S = 2.0                   # looked at the place this long and it is not there
    SOLID, SOLID_MAX, SOLID_FADE_S = 2.0, 6.0, 900.0
    CHECK_S = 240.0                   # ground not seen for this long is worth a look again
    STILL_S, MOVING_S = 1800.0, 900.0 # how long a remembered place is trusted
    REACH_M = 2.5                     # a way this long makes a thing 1/e as attractive
    PATCH, TURN_M = 5, 0.3            # cells of a patch; one rad of turning costs as much time as 0.3 m
    LEARN = 0.3                       # liking, Rescorla-Wagner
    PLAN_S, AHEAD_M = 1.0, 0.45
    GIVE_UP_S = 25.0                  # a place to look at that comes no nearer is left
    LEFT_S = 5.0                      # away this long: the visit is over
    NIGHT_S = 600.0                   # between two lives
    FRAME = ('place', 'seen', 'solid', 't', 'pose')
    MATCH_M = 0.20                    # so well must the old map fit

    def __init__(self):
        self.t = 0.0
        self.seen, self.since = {}, {}         # cell -> last seen, first seen
        self.solid = {}                        # cell -> [evidence, time]
        self.like = {}                         # kind or thing -> liking, 1 = like anything new
        self.gone, self.missing, self.startle = {}, {}, {}
        self.joy = {}                          # thing at the body -> [enjoyed, pains, time, novelty at first] of this visit
        self.surprises, self.checks = [], 0
        self.visit, self.visit_best, self.visit_t, self.visit_worth = None, 0.0, 0.0, 0.0
        self.patch, self.patch_old, self.choose_t = None, 0.0, NEVER
        self.found, self.found_before = 0, 0   # new things met on known ground
        self.cost, self.back, self.near, self.planned = {}, {}, set(), NEVER
        self.asleep = None                     # the former life's map as it was, while its place is not confirmed
        self.old = None                        # the map of the former life, not yet laid over
        self.woke = None
        self.known = set()                     # things of the former life

    # --- map -----------------------------------------------------------------------------------
    def cell(self, x, y):
        return math.floor(x / self.CELL), math.floor(y / self.CELL)

    def centre(self, c):
        return (c[0] + 0.5) * self.CELL, (c[1] + 0.5) * self.CELL

    def is_solid(self, c):
        s = self.solid.get(c)
        return s is not None and s[0] * math.exp(-(self.t - s[1]) / self.SOLID_FADE_S) >= self.SOLID

    def _evidence(self, c, e):
        s = self.solid.get(c)
        old = s[0] * math.exp(-(self.t - s[1]) / self.SOLID_FADE_S) if s else 0.0
        new = min(self.SOLID_MAX, old + e)
        if new > 0:
            self.solid[c] = [new, self.t]
        else:
            self.solid.pop(c, None)

    def _see(self, c):
        self.since.setdefault(c, self.t)
        self.seen[c] = self.t

    def look(self, t, x, y, yaw, d):
        """The echo: free as far as it reaches, solid where it comes back. Eyes: known ground is seen again."""
        self.t = t
        i, j = self.cell(x, y)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                if not self.is_solid((i + a, j + b)):
                    self._see((i + a, j + b))
        self.solid.pop((i, j), None)           # the body is here, so nothing solid is
        reach, c, s = 0.096 + d, math.cos(yaw), math.sin(yaw)
        last = None
        for r in np.arange(0.15, min(reach - 0.08, 1.2), 0.05):
            k = self.cell(x + r * c, y + r * s)
            if k != last:
                self._see(k)
                self._evidence(k, -0.3)
                last = k
        if d < 1.1:
            self._evidence(self.cell(x + (reach + 0.02) * c, y + (reach + 0.02) * s), 0.4)
        for a in np.linspace(-self.EYE_RAD, self.EYE_RAD, 7):
            ca, sa = math.cos(yaw + a), math.sin(yaw + a)
            for r in np.arange(0.2, self.EYE_M, self.CELL):
                k = self.cell(x + r * ca, y + r * sa)
                if self.is_solid(k):
                    break
                if k in self.seen:
                    self.seen[k] = self.t

    def clear(self, x0, y0, x1, y1, known=True, wide=False):
        """Nothing solid between two points; known: and every cell between has been seen free;
        wide: with room for the body, except where it stands already."""
        n = max(1, round(math.hypot(x1 - x0, y1 - y0) / 0.05))
        for k in range(n + 1):
            c = self.cell(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)
            if self.is_solid(c) or (known and c not in self.seen):
                return False
            if wide and c in self.near and k * 0.05 > 0.15:
                return False
        return True

    def walls(self, x, y, yaw, d):
        """A known surface ahead tells how far away the animal really is (boundary cells): m to go back."""
        c, s = math.cos(yaw), math.sin(yaw)
        for r in np.arange(0.12, 1.1, 0.02):
            k = self.cell(x + r * c, y + r * s)
            e = self.solid.get(k)
            if e is not None and e[0] >= self.SOLID_MAX / 2 and self.is_solid(k):
                off = 0.096 + d - r - 0.03             # the echo comes from the near side of the cell
                return off if abs(off) < 0.25 else 0.0
        return 0.0

    # --- planning ------------------------------------------------------------------------------
    def plan(self, x, y):
        """Wave from the body over the map: length of the way to every cell, and where it came from."""
        self.planned = self.t
        hard = {c for c in self.solid if self.is_solid(c)}
        near = self.near = {(i + a, j + b) for i, j in hard for a, b, _ in AROUND} - hard
        start = self.cell(x, y)
        self.cost, self.back = {start: 0.0}, {}
        if not self.seen:
            return
        cells = list(self.seen)
        lo = min(c[0] for c in cells) - 2, min(c[1] for c in cells) - 2
        hi = max(c[0] for c in cells) + 2, max(c[1] for c in cells) + 2
        done, heap = set(), [(0.0, start)]
        while heap:
            g, c = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            for a, b, l in AROUND:
                k = c[0] + a, c[1] + b
                if k in done or k in hard or (k in near and k not in self.seen) or not (lo[0] <= k[0] <= hi[0] and lo[1] <= k[1] <= hi[1]):
                    continue
                # close to something solid is slow, unknown ground may hold a surprise
                n = g + l * self.CELL * (3.0 if k in near else 1.0) * (1.0 if k in self.seen else 1.6)
                if n < self.cost.get(k, 1e9):
                    self.cost[k], self.back[k] = n, c
                    heapq.heappush(heap, (n, k))

    def way(self, x, y, gx, gy):
        """How long the way is, in m, or None if the map knows none."""
        c = self.cell(gx, gy)
        g = min((self.cost[k] for k in [c] + [(c[0] + a, c[1] + b) for a, b, _ in AROUND] if k in self.cost), default=None)
        return None if g is None else max(g, math.hypot(gx - x, gy - y))

    def step_to(self, x, y, gx, gy):
        """The next point of the way: as far along it as can be reached in a straight line."""
        if math.hypot(gx - x, gy - y) < 0.3 or self.clear(x, y, gx, gy, known=False, wide=True):
            return gx, gy
        c = self.cell(gx, gy)
        if c not in self.cost:
            around = [k for k in ((c[0] + a, c[1] + b) for a, b, _ in AROUND) if k in self.cost]
            if not around:
                return gx, gy
            c = min(around, key=self.cost.get)
        path = [c]
        while path[-1] in self.back:
            path.append(self.back[path[-1]])
        best = None
        for k in reversed(path):
            p = self.centre(k)
            if math.hypot(p[0] - x, p[1] - y) < 0.15:
                continue
            if best is not None and (not self.clear(x, y, *p, known=False, wide=True)
                                     or math.hypot(p[0] - x, p[1] - y) > self.AHEAD_M):
                break
            best = p
        return best or (gx, gy)

    # --- things: expected, missing, new --------------------------------------------------------
    def meet(self, b, sensed, d):
        """b: the action centres; sensed: names of what the senses report now."""
        dt = b.dt * b.every
        for n in sensed:
            if n not in self.missing:                      # met for the first time in this life
                here = self.cell(*b.place[n][:2])
                if self.t - self.since.get(here, self.t) > 30.0 and n not in self.known:
                    self._surprise('new', n, b)
                    self.found += 1
                    self.startle[n] = self.t
                elif n not in self.known:
                    self.found += 1
            if n in self.gone:
                del self.gone[n]
            self.missing[n] = 0.0
        for n, (x, y, seen) in b.place.items():
            if n in sensed or n in self.gone:
                continue
            dist, a = math.hypot(x - b.x, y - b.y), wrap(math.atan2(y - b.y, x - b.x) - b.yaw)
            if b.kind[n] == 'scent':
                must = dist < self.NOSE_M
            else:
                # the eyes need no ground that the echo has felt before: straight ahead the echo itself says now
                # that nothing stands in between. To the side, unknown ground may hide the thing (#455)
                ahead = abs(a) < 0.3
                must = 0.2 < dist < self.EYE_M and abs(a) < self.EYE_RAD and not (ahead and d + 0.096 < dist - 0.05) \
                    and self.clear(b.x, b.y, x, y, known=not ahead)
            self.missing[n] = self.missing.get(n, 0.0) + dt if must else max(0.0, self.missing.get(n, 0.0) - 0.2 * dt)
            if self.missing[n] > self.MISSING_S:
                self.gone[n] = self.t
                self._surprise('missing', n, b)
                r = 8 if b.kind[n] == 'moving' else 4      # where did it go? look around
                i, j = self.cell(x, y)
                for c in list(self.seen):
                    if (c[0] - i) ** 2 + (c[1] - j) ** 2 <= r * r:
                        self.seen[c] = self.t - self.CHECK_S * 2
        # one visit, one lesson
        for n in b.here:
            self.joy.setdefault(n, [0.0, 0, self.t, b.novelty[n]])[2] = self.t
        for n in list(self.joy):
            if self.t - self.joy[n][2] > self.LEFT_S * (3 if b.kind[n] == 'moving' else 1):      # the edge of a place flickers
                j, p, _, new = self.joy.pop(n)
                if new < 0.2:
                    continue                               # just passing by, nothing was expected
                r = max(-1.0, min(3.0, j / new - 0.5 * p))
                kind = b.kind[n]
                for key in (n, kind):
                    self._learn(key, r, self.like.get(kind, 1.0))

    def _learn(self, key, reward, first=1.0):
        v = self.like.get(key, first)
        self.like[key] = v + self.LEARN * (reward - v)

    def enjoy(self, n, amount):
        if n in self.joy:
            self.joy[n][0] += amount

    def hurt(self, target):
        if target in self.joy:
            self.joy[target][1] += 1

    def liking(self, name, kind):
        return max(0.2, min(2.5, self.like.get(name, self.like.get(kind, 1.0))))

    def _surprise(self, what, name, b):
        self.surprises.append((round(self.t, 1), what, name, round(b.x, 2), round(b.y, 2)))

    # --- what to look after ---------------------------------------------------------------------
    def stale(self, c):
        """0: just seen, 1: never seen, or not for a long time."""
        last = self.seen.get(c)
        return 1.0 if last is None else 1.0 - math.exp(-max(0.0, self.t - last - 20.0) / self.CHECK_S)

    def _patch(self, k):
        """How much there is to see again in one patch of ground."""
        n = self.PATCH
        return sum(self.stale((k[0] * n + a, k[1] * n + b)) for a in range(n) for b in range(n)
                   if (k[0] * n + a, k[1] * n + b) in self.cost) / n ** 2

    def effort(self, x, y, yaw, gx, gy, way):
        """Way in m; turning takes time too, 1 rad as long as 0.3 m."""
        return way + self.TURN_M * abs(wrap(math.atan2(gy - y, gx - x) - yaw))

    def place_to_check(self, x, y, yaw):
        """The patch of ground where a look is worth most: long not seen or never, and not far."""
        if self.visit is not None:
            gx, gy = self.centre(self.visit)
            way = self.way(x, y, gx, gy)
            if way is not None and way < self.visit_best - 0.05:
                self.visit_best, self.visit_t = way, self.t
            left = self._patch(self.patch)
            done = left < 0.4 * self.patch_old
            if done or way is None or way < 0.12 or self.t - self.visit_t > self.GIVE_UP_S:
                if not done:                               # no way there: leave it alone for a while
                    n = self.PATCH
                    for a in range(n):
                        for b in range(n):
                            self.seen[self.patch[0] * n + a, self.patch[1] * n + b] = self.t
                    if way is not None and way >= 0.12:    # it tried in vain: something is in the way there
                        px, py = self.step_to(x, y, gx, gy)
                        a = math.atan2(py - y, px - x)
                        for q in (0.15, 0.25):
                            self._evidence(self.cell(x + q * math.cos(a), y + q * math.sin(a)), 3.0)
                        self.planned = NEVER
                self.checks += done
                # does it pay to go and look? learned like the liking of things
                self._learn('looking', 3.0 * min(1, self.found - self.found_before))
                self.visit = None
        if self.visit is None and self.t >= self.choose_t:
            self.choose_t = self.t + 1.0
            n, best, pick, near = self.PATCH, 0.05, None, {}
            for c, g in self.cost.items():
                k = c[0] // n, c[1] // n
                off = abs(c[0] - k[0] * n - n // 2) + abs(c[1] - k[1] * n - n // 2)
                if k not in near or (off, g) < near[k][:2]:
                    near[k] = off, g, c
            for k, (_, g, c) in near.items():
                old = self._patch(k)
                if old < 0.15 or g < 0.4:
                    continue
                v = old * math.exp(-self.effort(x, y, yaw, *self.centre(c), g) / self.REACH_M)
                if v > best:
                    best, pick = v, (c, k, old)
            if pick is not None:
                self.visit, self.patch, self.patch_old = pick
                self.visit_t, self.found_before = self.t, self.found
                self.visit_best = self.way(x, y, *self.centre(self.visit)) or 9.0
        if self.visit is None:
            self.visit_worth = 0.0
            return None
        gx, gy = self.centre(self.visit)
        way = self.effort(x, y, yaw, gx, gy, self.way(x, y, gx, gy) or 9.0)
        self.visit_worth = self.patch_old * math.exp(-way / self.REACH_M) * (
            1.0 if self.old is not None else max(0.35, self.liking('looking', 'looking')))     # lost: find out where
        return gx, gy

    # --- a second life --------------------------------------------------------------------------
    def save(self, path, b):
        data = dict(version=__version__, t=round(self.t, 1), pose=[b.x, b.y, b.yaw], fear=b.fear, novelty=b.novelty, kind=b.kind,
                    place={n: list(p) for n, p in b.place.items() if n not in self.gone}, like=self.like,
                    seen=[[*c, round(v, 1)] for c, v in self.seen.items()],
                    solid=[[*c, round(v[0], 2), round(v[1], 1)] for c, v in self.solid.items() if self.is_solid(c)])
        if self.old is not None:               # it never found out where it was: the old map stays
            for k in self.FRAME:
                data[k] = self.old[k]
        with open(path + '.part', 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(path + '.part', path)

    def load(self, path, b):
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        if data.get('version', '').split('.')[0] != __version__.split('.')[0]:
            raise ValueError(f'{path}: memory of another version')
        b.fear = float(data['fear'])
        b.novelty = {n: min(1.0, v + self.NIGHT_S / b.RECOVER_S) for n, v in data['novelty'].items()}
        b.kind = dict(data['kind'])
        self.like, self.known = dict(data['like']), set(data['novelty'])
        # an animal wakes up where it fell asleep; if what it meets does not fit, it is lost (moved)
        ago = data['t'] + self.NIGHT_S
        b.x, b.y, b.yaw = b_pose = [float(v) for v in data['pose']]
        b.heading = b_pose[2]
        b.place = {n: (p[0], p[1], p[2] - ago) for n, p in data['place'].items()}
        self.seen = {(i, j): t - ago for i, j, t in data['seen']}
        self.since = dict(self.seen)
        self.solid = {(i, j): [min(e, 3.0), 0.0] for i, j, e, _ in data['solid']}
        self.asleep = {k: data[k] for k in self.FRAME}     # kept until it is sure where it is

    def moved(self, b, off):
        """Known things are not where they should be: somebody carried the sleeping animal away."""
        if self.asleep is None:
            return
        far = [math.hypot(b.place[n][0] - b.x - off[n][0], b.place[n][1] - b.y - off[n][1])
               for n in off if n in self.asleep['place'] and b.kind[n] != 'moving' and n in b.place]
        if not far:
            return
        if float(np.median(far)) > 0.4:
            self.old, self.woke = self.asleep, None
            b.place = {}
            self.seen, self.since, self.solid, self.missing, self.gone = {}, {}, {}, {}, {}
            self.visit, self.planned = None, NEVER
            b.trodden, b.danger = {}, {}
            self._surprise('lost', '', b)
        elif len(far) > 1:
            self.woke = round(self.t, 1)
        else:
            return                             # one thing that fits is not enough to be sure
        self.asleep = None

    def recognise(self, b):
        """Two things known from before, seen now: that fixes where the animal is on the old map."""
        if self.old is None:
            return
        both = [n for n in b.place if n in self.old['place'] and b.kind[n] != 'moving' and self.t - b.place[n][2] < 60]
        if len(both) < 2:
            return
        p = np.array([self.old['place'][n][:2] for n in both])
        q = np.array([b.place[n][:2] for n in both])
        if max(np.hypot(*(p - p[0]).T)) < 0.4:
            return
        pc, qc = p - p.mean(0), q - q.mean(0)
        a = math.atan2(float((pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0]).sum()), float((pc * qc).sum()))
        c, s = math.cos(a), math.sin(a)
        rot = np.array([[c, -s], [s, c]])
        err = np.hypot(*(pc @ rot.T - qc).T)
        if err.max() > self.MATCH_M:
            return
        shift = q.mean(0) - rot @ p.mean(0)

        def new(x, y):
            v = rot @ np.array([x, y]) + shift
            return float(v[0]), float(v[1])
        ago = self.old['t'] + self.NIGHT_S             # everything old happened before the night
        for n, (x, y, seen) in self.old['place'].items():
            if n not in b.place:
                b.place[n] = (*new(x, y), seen - ago)
                b.kind.setdefault(n, 'object')
        for i, j, seen in self.old['seen']:
            k = self.cell(*new(*self.centre((i, j))))
            if k not in self.seen:
                self.seen[k] = self.since[k] = seen - ago
        for i, j, e, _ in self.old['solid']:
            k = self.cell(*new(*self.centre((i, j))))
            if k not in self.solid and self.seen.get(k, NEVER) < 0:
                self.solid[k] = [min(e, 3.0), self.t]
        self.old, self.woke = None, round(self.t, 1)

    # --- what it tells ---------------------------------------------------------------------------
    def report(self, b):
        kinds = {k: v for k, v in self.like.items() if k in b.kind.values()}
        last = self.surprises[-1] if self.surprises and self.t - self.surprises[-1][0] < 8.0 else None
        return dict(centre_visit=int(self.visit is not None and b.target is None),
                    centre_surprise=f'{last[1]} {last[2]}'.strip() if last else '',
                    centre_surprises=len(self.surprises), centre_favourite=max(kinds, key=kinds.get) if kinds else '',
                    centre_known=len(b.novelty), centre_lost=int(self.old is not None))

    def summary(self):
        like = ', '.join(f'{k} {v:.2f}' for k, v in sorted(self.like.items()) if k in ('scent', 'object', 'moving', 'looking'))
        return (f'{len(self.seen)} cells seen, {sum(self.is_solid(c) for c in self.solid)} solid, '
                f'{len(self.surprises)} surprises, {self.checks} looks after old ground, liking: {like or "nothing yet"}')
