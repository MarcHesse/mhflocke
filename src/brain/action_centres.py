"""
MH-FLOCKE -- action centres: what the animal wants, what it fears, and the one thing it does
============================================================================================
25.12.2026, logbook #439, #440. Switch: train_baby --centres on.

Drives, curiosity and emotions used to reach the body only as a tempo. Here they get a place:

    curiosity   everything sensed is interesting at first; being at it wears that off (habituation)
    play        a thing that moves when touched is new again, until the animal has had enough
    fear        an echo close ahead means nothing at first. When the animal walks and gets no
                further, that hurts, and the echo close ahead comes to mean "this will hurt"
    frustration wanting something and not getting nearer: what stands ahead is to blame and is
                feared from then on; if that does not help either, the thing is left for a while
    selection   one thing wins and keeps winning for a while (basal ganglia)
    target map  36 directions around the body: the winner attracts, feared places repel,
                unknown ground attracts a little (superior colliculus / tectum)

Out comes one action: walk with steering, turn on the spot, back up, or stay and investigate.
Going around an obstacle is not programmed anywhere: it is attraction plus fear on one map.

This is a rate model, not a spiking one. It knows its position only from its own gait command and
the gyro. Without place_memory.py places are remembered for minutes only. What it senses comes
from outside.
Biology: Isa et al. 2021 (tectum), Prescott et al. 2006 (selection on a robot), Ahmadlou et al.
2021 (curiosity), Gloveli et al. 2023 (play), Mowrer (fear and relief).
"""
__version__ = "0.1.4"     # module version (MAJOR.MINOR.PATCH)
#   0.1.4 (27.12.2026): zeal and patience can be set from outside (experience.py, #451); 1 = unchanged;
#   rest(): asleep it wants nothing and nothing hurts (#455)
#   0.1.3 (25.12.2026): optional place memory (place_memory.py, #445); without it unchanged
__logbook__ = 440
__status__ = "neu"

import math

import numpy as np

N_DIR = 36
OFFSETS = (np.arange(N_DIR) - N_DIR // 2) * 2 * math.pi / N_DIR      # 0 = straight ahead, + = left
PARTS = ('curiosity', 'play', 'fear', 'habituation', 'selection', 'frustration')


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ActionCentres:
    EVERY_S = 0.1                     # decisions; the path is integrated in every step
    SPEED = dict(walk=0.045, turn=0.0, back=-0.024, stay=0.0)        # m/s, measured on the whole body
    SLOWER = 0.017
    AT_M = 0.18                       # torso to thing: investigate
    HABITUATE_S, RECOVER_S = 12.0, 900.0
    WORTH = 0.25                      # below this novelty a thing is not wanted any more
    PLAY_COST, PLAY_REST_S = 0.10, 300.0
    PAIN_M, PAIN_S, NO_WAY = 0.30, 2.0, 0.4    # "I walk, but it does not come closer" (#439)
    SIGHT_S, SIGHT_NO_WAY, TURN = 4.0, 0.3, 0.10     # the same with things in sight; slowest turn, rad/s
    NOISE = 0.05                      # of the distance, one look at a thing
    LEARN = 0.34                      # three painful meetings make the echo fully feared
    NEAR_M, CLEAR_M = 0.13, 0.22      # feared echo this close: back up until this far
    FEAR_M, FADE_S = 0.70, 240.0
    CELL = 0.05
    NEARER_M, PATIENCE_S = 0.05, 12.0      # no 5 cm nearer in this time with something ahead: frustration
    GIVE_UP_S, ASIDE_S = 90.0, 180.0       # no way at all: leave the thing, for how long
    KNOWN_S = 3.0                     # seconds until a place is known ground
    zeal, patience = 1.0, 1.0         # learned: how sharply it turns, how long it keeps trying
    pace = 1.0                        # tempo of the gait; the speed grows with it (measured 0.6 to 1.2, #451)

    def __init__(self, dt, seed=0, without=(), memory=None):
        unknown = set(without) - set(PARTS)
        if unknown:
            raise ValueError(f'unknown part {sorted(unknown)}, known: {PARTS}')
        self.dt, self.without = float(dt), frozenset(without)
        self.rng = np.random.default_rng([int(seed), 440])
        self.every = max(1, round(self.EVERY_S / self.dt))
        self.x = self.y = self.yaw = self.t = 0.0
        self.novelty, self.place, self.kind = {}, {}, {}      # per thing; place = (x, y, last seen)
        self.fear = 0.0                                       # what a close echo means, 0..1, learned
        self.danger = {}                                      # cell -> (weight, time)
        self.trodden = {}                                     # cell -> seconds spent there
        self.playful = 1.0
        self.here = set()
        self.target, self.action, self.steer, self.heading = None, 'walk', 0.0, 0.0
        self.echo = []                                        # (time, distance, believed way, heading)
        self.sight = []                                       # (time, believed way, heading, {thing: offset})
        self.turned = []                                      # (time, heading) while turning
        self.way = 0.0
        self.escape, self.fled = '', -1e9
        self.best, self.nearer, self.tried, self.aside = 9.0, 0.0, 0.0, {}     # frustration
        self.frustrations = 0
        self.pains, self.pain, self.left, self.n = 0, False, 0.0, 0
        self.map = np.zeros(N_DIR)
        self.memory, self.goal = memory, None                 # goal: the point it heads for, with memory

    @property
    def due(self):
        """The next step decides: only then the things around are looked at."""
        return (self.n + 1) % self.every == 0

    # --- senses ------------------------------------------------------------------------------
    def step(self, things, distance, yaw_rate, exploration=1.0, play=1.0, fallen=False):
        """things: [(name, kind, bearing rad, distance m)] sensed now; distance: ultrasonic, m;
        yaw_rate: gyro, rad/s; exploration, play: strength of the drives, 0..1.
        Returns (action, steering -1..1)."""
        dt = self.dt
        self.t += dt
        self.n += 1
        self.yaw += yaw_rate * dt
        v = 0.0 if fallen else self.SPEED[self.action] * self.pace
        if self.action == 'walk':
            v -= self.SLOWER * self.pace * abs(self.steer)            # curves are slower
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        self.way += v * dt
        self.left = max(0.0, self.left - dt)
        if self.n % self.every == 0:
            if fallen:
                self._forget_window()
            else:
                self._sense(things)
                self._feel(float(distance))
                if self.memory:
                    self._remember([n for n, _, _, _ in things], float(distance))
                self._decide(float(distance), float(exploration), float(play))
        return self.action, self.steer

    def rest(self, yaw_rate):
        """Asleep: time goes on, the animal goes nowhere, wants nothing, and lying still is no effort without effect.
        What it was after waits for the morning."""
        dt = self.dt
        self.t += dt
        self.n += 1
        self.yaw += yaw_rate * dt
        self.nearer += dt
        self.tried += dt
        if self.memory:
            self.memory.visit_t += dt
        self._forget_window()
        self.pain, self.left, self.action, self.steer = False, 0.0, 'stay', 0.0
        if self.n % self.every == 0:                      # rested, the known is a little new again
            for name, n in self.novelty.items():
                self.novelty[name] = min(1.0, n + dt * self.every / self.RECOVER_S)
            self.playful = min(1.0, self.playful + dt * self.every / self.PLAY_REST_S)
        return self.action, self.steer

    def _sense(self, things):
        dt = self.dt * self.every
        here, off = set(), {}
        for name, kind, bearing, dist in things:
            a = self.yaw + bearing
            off[name] = dist * math.cos(a), dist * math.sin(a)
        if self.memory:
            self.memory.moved(self, off)
        # things that stay where they are tell the animal where it is itself
        gone = self.memory.gone if self.memory else ()
        still = [n for n, k, _, _ in things if k != 'moving' and n in self.place and n not in gone]
        if still and self.memory:                         # and which way it looks
            turn = [wrap(math.atan2(self.place[n][1] - self.y, self.place[n][0] - self.x) - math.atan2(off[n][1], off[n][0]))
                    for n in still if math.hypot(*off[n]) > 0.4]
            if turn and max(map(abs, turn)) < 0.6:
                self.yaw += 0.02 * float(np.mean(turn))
        if still:
            self.x += 0.2 * float(np.mean([self.place[n][0] - off[n][0] for n in still]) - self.x)
            self.y += 0.2 * float(np.mean([self.place[n][1] - off[n][1] for n in still]) - self.y)
        self.sight.append((self.t, self.way, self.yaw, {n: off[n] for n, k, _, _ in things if k != 'moving'}))
        for name, kind, bearing, dist in things:
            spot = self.x + off[name][0], self.y + off[name][1]
            if name in still:                             # known places are corrected slowly
                old = self.place[name]
                spot = 0.98 * old[0] + 0.02 * spot[0], 0.98 * old[1] + 0.02 * spot[1]
            if kind == 'moving' and name in self.place and 'play' not in self.without:
                old = self.place[name]
                # it moved while I was looking: new again, and that is fun, up to a point
                if self.t - old[2] < 1.0 and math.hypot(spot[0] - old[0], spot[1] - old[1]) > 0.02 \
                        and self.novelty[name] < 1.0:
                    self.novelty[name] = 1.0
                    if self.memory:
                        self.memory.enjoy(name, 1.0)
                    self.playful = max(0.0, self.playful - self.PLAY_COST)
            self.place[name], self.kind[name] = (*spot, self.t), kind
            self.novelty.setdefault(name, 1.0)
            if dist < self.AT_M:
                here.add(name)
        for name, n in self.novelty.items():
            if name in here and 'habituation' not in self.without:
                self.novelty[name] = max(0.0, n - dt / self.HABITUATE_S)
                if self.memory:
                    self.memory.enjoy(name, n - self.novelty[name])
            else:
                self.novelty[name] = min(1.0, n + dt / self.RECOVER_S)
        self.playful = min(1.0, self.playful + dt / self.PLAY_REST_S)
        self.here = here
        self._know(self.x, self.y, dt)

    def _remember(self, sensed, d):
        m = self.memory
        if d < 1.0:
            back = 0.05 * m.walls(self.x, self.y, self.yaw, d)
            self.x -= back * math.cos(self.yaw)
            self.y -= back * math.sin(self.yaw)
        m.look(self.t, self.x, self.y, self.yaw, d)
        for n in sensed:
            if self.place[n][2] != self.t:
                raise RuntimeError(f'memory: {n} was sensed but has no place')
        m.meet(self, sensed, d)
        m.recognise(self)
        if self.pain:
            m.hurt(self.target)
        if self.t - m.planned > m.PLAN_S:
            m.plan(self.x, self.y)

    def _know(self, x, y, seconds):
        """Being somewhere, or seeing what is there, takes the interest out of the place."""
        i, j = self._cell(x, y)
        for c in ((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            self.trodden[c] = min(self.KNOWN_S, self.trodden.get(c, 0.0) + seconds)

    def _forget_window(self):
        self.echo.clear()
        self.sight.clear()
        self.turned.clear()

    @staticmethod
    def _ends(a):
        k = max(1, len(a) // 3)
        return a[:k], a[-k:]

    def _no_closer(self, d):
        """Walking, something is ahead, and the echo does not get shorter."""
        if d > 3.0:                                       # no echo says nothing
            self.echo.clear()
            return False
        self.echo.append((self.t, d, self.way, self.yaw))
        while self.t - self.echo[0][0] > self.PAIN_S:
            self.echo.pop(0)
        if self.t - self.echo[0][0] < 0.9 * self.PAIN_S:
            return False
        a, b = (np.mean(e, axis=0) for e in self._ends(self.echo))
        part, straight = (self.NO_WAY, 0.15) if d < self.PAIN_M else (self.SIGHT_NO_WAY, 0.05)
        if d >= self.PAIN_M and abs(self.steer) > 0.1:
            return False                                  # in a curve the echo tells little
        if d >= self.PAIN_M and max(e[1] for e in self.echo) - min(e[1] for e in self.echo) > 0.06:
            return False                                  # the beam slipped off an edge
        went = b[2] - a[2]
        if d >= self.PAIN_M and (1 - part) * went < 1.7 * d * abs(b[3] - a[3]):
            return False                                  # a slight turn at a slanting far wall does the same
        return bool(abs(b[3] - a[3]) < straight and a[1] - b[1] < part * went)

    def _no_way(self):
        """Walking, and the things in sight stay where they are."""
        while self.t - self.sight[0][0] > self.SIGHT_S:
            self.sight.pop(0)
        if self.t - self.sight[0][0] < 0.9 * self.SIGHT_S:
            return False
        a, b = self._ends(self.sight)
        both = set.intersection(*(set(e[3]) for e in a + b))
        if not both:
            return False
        head = float(np.mean([e[2] for e in self.sight]))
        ahead = np.array([math.cos(head), math.sin(head)])
        at = lambda part: np.mean([[e[3][n] for n in both] for e in part], axis=(0, 1)) @ ahead
        believed = np.mean([e[1] for e in b]) - np.mean([e[1] for e in a])
        came = at(a) - at(b)
        # the senses are noisy: it hurts only if the missing way is clearly more than their error
        far = math.hypot(*np.mean([[e[3][n] for n in both] for e in b], axis=(0, 1)))
        error = self.NOISE * far * math.sqrt(1 / len(a) + 1 / len(b)) / math.sqrt(len(both))
        return bool(came < self.SIGHT_NO_WAY * believed and believed - came > 4 * error)

    def _no_turn(self):
        """Turning on the spot, and the gyro does not agree."""
        self.turned.append((self.t, self.yaw))
        while self.t - self.turned[0][0] > self.SIGHT_S:
            self.turned.pop(0)
        t0, yaw0 = self.turned[0]
        return self.t - t0 > 0.9 * self.SIGHT_S and abs(self.yaw - yaw0) < self.NO_WAY * self.TURN * (self.t - t0)

    def _feel(self, d):
        """Pain is effort without effect: the animal acts, and its senses say that nothing happens."""
        walk, turn = self.action == 'walk', self.action == 'turn'
        if not walk:
            self.echo.clear()
            self.sight.clear()
        if not turn:
            self.turned.clear()
        blocked = walk and self._no_closer(d)
        self.pain = blocked or (walk and self._no_way()) or (turn and self._no_turn())
        if self.pain:
            self.pains += 1
            self._forget_window()
            if 'fear' not in self.without:
                if blocked and d < self.PAIN_M:           # what was ahead then is feared from now on
                    self.fear = min(1.0, self.fear + self.LEARN)
                if walk:                                  # and so is this place, echo or not
                    c = self._cell(self.x + 0.15 * math.cos(self.yaw), self.y + 0.15 * math.sin(self.yaw))
                    self.danger[c] = (1.0, self.t)
        if d < 0.6:                                       # behind a surface there is no ground to explore
            for r in np.arange(0.096 + d, 0.65, self.CELL):
                self._know(self.x + r * math.cos(self.yaw), self.y + r * math.sin(self.yaw), 0.3)
        if d < 0.6 and self.fear > 0:                     # the feared thing gets a place on the map
            reach = 0.096 + d                             # the sensor sits in front of the torso
            c = self._cell(self.x + reach * math.cos(self.yaw), self.y + reach * math.sin(self.yaw))
            self.danger[c] = (self.fear, self.t)

    # --- one wins ----------------------------------------------------------------------------
    def _wants(self, exploration, play):
        out = {}
        for name, n in self.novelty.items():
            if n < self.WORTH or 'curiosity' in self.without or self.t < self.aside.get(name, 0.0):
                continue
            if self.memory:                               # out of sight is not out of mind
                m = self.memory
                if name in m.gone or name not in self.place:
                    continue
                x, y, seen = self.place[name]
                far = m.way(self.x, self.y, x, y)
                if far is None:
                    far = 1.5 * math.hypot(x - self.x, y - self.y)
                w = n * math.exp(-(self.t - seen) / (m.MOVING_S if self.kind[name] == 'moving' else m.STILL_S))
                far = m.effort(self.x, self.y, self.yaw, x, y, far)
                w *= math.exp(-far / m.REACH_M) * m.liking(name, self.kind[name])
                if self.t - m.startle.get(name, -1e9) < 120.0:
                    w *= 1.5                              # new on well known ground
                if self.kind[name] == 'moving' and 'play' not in self.without:
                    w *= self.playful
                if w > 0.05:
                    out[name] = w
                continue
            x, y, seen = self.place[name]
            sure = math.exp(-(self.t - seen) / 60.0)      # out of sight fades out of mind
            w = n * sure * math.exp(-math.hypot(x - self.x, y - self.y) / 1.5)
            if self.kind[name] == 'moving':
                w *= 1.3 * self.playful * (0.5 + play) if 'play' not in self.without else 1.0
            else:
                w *= 0.5 + exploration
            if w > 0.05:
                out[name] = w
        return out

    def _frustrated(self, d, before):
        """The wanted thing does not come nearer, however busy the animal is."""
        if self.target is None or 'frustration' in self.without:
            return
        x, y, _ = self.place[self.target]
        dist = math.hypot(x - self.x, y - self.y)
        if self.target != before or self.target in self.here:
            self.best, self.nearer, self.tried = dist, self.t, self.t
        elif dist < self.best - self.NEARER_M:
            self.best, self.nearer, self.tried = dist, self.t, self.t
        elif self.t - self.nearer > self.GIVE_UP_S:
            self.aside[self.target] = self.t + self.ASIDE_S
            self.target = None
        elif self.t - self.tried > self.PATIENCE_S * self.patience and d < self.PAIN_M and self.action != 'back':
            self.tried = self.t
            self.frustrations += 1
            self.pain = True                              # step back and look for another way
            if 'fear' not in self.without:
                self.fear = min(1.0, self.fear + self.LEARN)
                reach = 0.096 + d
                self.danger[self._cell(self.x + reach * math.cos(self.yaw), self.y + reach * math.sin(self.yaw))] = (1.0, self.t)

    def _decide(self, d, exploration, play):
        wants = self._wants(exploration, play)
        if self.target in wants:
            wants[self.target] += 0.15                    # the winner keeps the floor
        before = self.target
        self.target = max(wants, key=wants.get) if wants else None
        look_there = None
        if self.memory:                                   # a thing, or going to see what has changed?
            look_there = self.memory.place_to_check(self.x, self.y, self.yaw)
            if self.target is not None and look_there is not None \
                    and self.memory.visit_worth + (0.1 if before is None else 0.0) > wants[self.target]:
                self.target = None
        self._frustrated(d, before)
        look = self.yaw + OFFSETS
        self.goal = None
        if self.memory:
            self.goal = look_there if self.target is None else self.place[self.target][:2]
            if self.goal is not None and self.target not in self.here:
                self.goal = self.memory.step_to(self.x, self.y, *self.goal)
            if self.target is not None:
                self.memory.visit_t = self.t              # it is not on its way there now

        def pull(name):
            x, y = self.goal if self.memory else self.place[name][:2]
            return np.exp(-(wrap(look - math.atan2(y - self.y, x - self.x)) / 0.9) ** 2)

        wanted = self.target is not None or self.goal is not None
        if not wanted:
            m = np.zeros(N_DIR)
        elif 'selection' in self.without:                 # everything pulls at once
            m = sum(w * pull(k) for k, w in wants.items())
        else:
            m = pull(self.target)
        r = np.arange(0.10, 0.65, 0.05)
        px, py = self.x + r * np.cos(look)[:, None], self.y + r * np.sin(look)[:, None]
        cx, cy = np.floor(px / self.CELL).astype(int), np.floor(py / self.CELL).astype(int)
        known, bad = np.zeros(px.shape), np.zeros(px.shape)
        for i in range(N_DIR):
            for j in range(len(r)):
                c = (cx[i, j], cy[i, j])
                known[i, j] = self.trodden.get(c, 0.0)
                w = self.danger.get(c)
                if w:
                    bad[i, j] = w[0] * math.exp(-(self.t - w[1]) / self.FADE_S)
        m = m + (0.05 if wanted else 0.6) * (1 - known.mean(1) / self.KNOWN_S) * np.exp(-np.abs(OFFSETS) / 3)
        b = (bad * (1 - r / (self.FEAR_M + 0.05))).max(1)
        side = np.maximum(np.roll(b, 1), np.roll(b, -1))  # the body is wider than a line
        wide = np.maximum(np.roll(b, 2), np.roll(b, -2))
        m = m - 2.2 * np.maximum(b, np.maximum(side, 0.7 * wide))
        m = m + 0.15 * np.exp(-(wrap(look - self.heading) / 0.4) ** 2)       # no dithering
        self.map = m
        # a turn towards unknown ground is finished first; a target may move, ground does not
        if not (self.action == 'turn' and not wanted and before is None and not self.pain):
            self.heading = wrap(look[int(m.argmax())])
        self._act(d, wrap(self.heading - self.yaw))

    # --- one action --------------------------------------------------------------------------
    def _act(self, d, err):
        scared = self.fear > 0.6 and d < self.NEAR_M
        if self.pain or scared:
            # what did not help a moment ago is not tried again if the way ahead is free
            again = self.pain and self.t - self.fled < 20.0 and self.escape == 'back' and d > 0.4
            self.escape = 'walk' if again else 'back'
            self.fled = self.t
            self.action, self.steer, self.left = self.escape, 0.0, 6.0
        elif self.action == self.escape == 'walk' and self.left > 3.0:
            pass
        elif self.action == 'back' and self.left > 0 and (d < self.CLEAR_M or self.left > 3.0):
            pass                                          # until there is room, 3 to 6 s
        elif self.target in self.here and self.kind[self.target] != 'moving' and self.target is not None:
            self.action, self.steer = 'stay', 0.0
        elif abs(err) > (0.25 if self.action == 'turn' else 0.35 if d < self.PAIN_M else 0.9):
            # with something close ahead there is no room for a curve
            # nearly behind the animal left and right are the same: it keeps the side it began with
            side = self.steer if self.action == 'turn' and abs(err) > 2.0 else math.copysign(1.0, err)
            if side != self.steer:
                self.turned.clear()
            self.action, self.steer = 'turn', side
        else:
            self.action, self.steer = 'walk', max(-0.6, min(0.6, 1.5 * self.zeal * err))

    @staticmethod
    def _cell(x, y):
        return math.floor(x / ActionCentres.CELL), math.floor(y / ActionCentres.CELL)
