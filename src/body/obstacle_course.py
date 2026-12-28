"""
MH-FLOCKE -- obstacle course: one box after the other in front of the walking robot
===================================================================================
24.12.2026, logbook #434, #435. Switch: train_baby --obstacle-course TRAIN:TEST.

The robot walks without being reset. After some free walking a box appears ahead of it, a
little to the side and at an angle. An approach ends

    reflex   the ultrasonic distance fell to 0.20 m, the emergency reflex turns for 1 s
    contact  the robot touched the box without the sensor warning of it
    fall     the robot fell
    timeout  60 s without passing
    clean    the box is behind the robot or it has walked away

and the box disappears again. Everything but clean counts as failed. The teaching signal for
the avoidance zone comes with the reflex ('paired') or as often, but 3 to 20 s later ('random').
"""
__version__ = "0.1.0"     # module version (MAJOR.MINOR.PATCH)
__logbook__ = 435
__status__ = "neu"

import json
import math

import mujoco
import numpy as np

BOX = 'course_box'
HALF = (0.25, 0.05, 0.075)
AWAY = 1000.0


def inject_box(scene_xml):
    if scene_xml.count('</mujoco>') != 1:
        raise RuntimeError('obstacle course: unexpected scene file')
    return scene_xml.replace('</mujoco>', f'''  <worldbody>
    <geom name="{BOX}" type="box" size="{HALF[0]} {HALF[1]} {HALF[2]}" pos="{AWAY} 0 {HALF[2]}"
          rgba="0.55 0.45 0.35 1" friction="0.8 0.01 0.001"/>
  </worldbody>
</mujoco>''')


class ObstacleCourse:
    AHEAD, SIDE, TILT = 0.84, 0.15, 0.7       # m, m, rad: box centre from the torso, both ways
    REFLEX_M, REFLEX_S, REFLEX_STEER = 0.20, 1.0, 0.6
    NEAR_M, FREE_S, FIRST_S, MAX_S = 0.60, (2.0, 5.0), 10.0, 60.0

    def __init__(self, model, data, dt, train, test, teacher, seed):
        self.m, self.d, self.dt = model, data, float(dt)
        self.box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BOX)
        if self.box < 0:
            raise RuntimeError('obstacle course: the scene has no box')
        # The box is static for MuJoCo. The bounding tree of static geoms is built once, so a
        # moved box would be missed without this.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        model.geom_sameframe[self.box] = 0        # otherwise its own rotation is ignored
        self.train, self.total, self.teacher = int(train), int(train) + int(test), teacher
        self.rng = np.random.default_rng([int(seed), 434])           # the boxes, same in every arm
        self.late = np.random.default_rng([int(seed), 433])          # when a late lesson comes
        self.state, self.left, self.t = 'free', self.FIRST_S, 0.0
        self.trial, self.lessons, self.lesson_left, self.lines = 0, [], 0.0, []
        self.outcome = None
        self._new_record()

    def _new_record(self):
        self.near, self.free, self.first = [0.0, 0], [0.0, 0], None
        self.turn, self.free_s, self.start = 0.0, 0.0, self.t
        self.yaw = self._yaw()

    def _yaw(self):
        w, x, y, z = self.d.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def done(self):
        return self.trial >= self.total

    @property
    def testing(self):
        return self.trial >= self.train

    def _place(self, x, y, angle):
        self.m.geom_pos[self.box][:2] = x, y
        self.m.geom_quat[self.box] = math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)
        mujoco.mj_forward(self.m, self.d)

    def _end(self, outcome):
        self.outcome = outcome
        if not self.testing and outcome == 'reflex' and self.teacher == 'random':
            self.lessons.append(self.t + self.late.uniform(3.0, 20.0))

    def _finish(self):
        mean = lambda a: round(a[0] / a[1], 4) if a[1] else None
        r = dict(trial=self.trial, phase='test' if self.testing else 'train', outcome=self.outcome,
                 seconds=round(self.t - self.start, 1), steer_near=mean(self.near), steer_free=mean(self.free),
                 turn_free=round(math.degrees(self.turn) / max(self.free_s, self.dt), 3), first_turn_m=self.first)
        self.lines.append(r)
        print('  COURSE ' + json.dumps(r), flush=True)
        self.trial += 1
        self._place(AWAY, 0.0, 0.0)
        self.state, self.left = 'free', self.rng.uniform(*self.FREE_S)
        self._new_record()

    def step(self, distance, steer, fallen):
        """Before the brain acts. steer: what the avoidance steered in the last step.
        Returns (lesson for the climbing fibres, steering of the reflex)."""
        self.t += self.dt
        self.left -= self.dt
        if self.done:
            return False, 0.0
        yaw = self._yaw()
        x, y = float(self.d.qpos[0]), float(self.d.qpos[1])
        if self.state == 'free':
            self.free[0] += steer
            self.free[1] += 1
            self.turn += (yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.free_s += self.dt
            if self.left <= 0 and not fallen:
                side = self.rng.uniform(-self.SIDE, self.SIDE)
                angle = yaw + math.pi / 2 + self.rng.uniform(-self.TILT, self.TILT)
                c, s = math.cos(yaw), math.sin(yaw)
                self._place(x + self.AHEAD * c - side * s, y + self.AHEAD * s + side * c, angle)
                self.angle, self.state, self.left = angle, 'approach', self.MAX_S
        elif self.state == 'approach':
            if distance < self.NEAR_M:
                self.near[0] += steer
                self.near[1] += 1
            if self.first is None and abs(steer) > 0.3:
                self.first = round(float(distance), 3)
            bx, by = self.m.geom_pos[self.box][:2]
            dx, dy = x - bx, y - by
            c, s = math.cos(self.angle), math.sin(self.angle)
            gap = math.hypot(max(abs(c * dx + s * dy) - HALF[0], 0), max(abs(-s * dx + c * dy) - HALF[1], 0))
            ahead = -dx * math.cos(yaw) - dy * math.sin(yaw)
            touch = any(self.box in (k.geom1, k.geom2) for k in self.d.contact[:self.d.ncon])
            if fallen:
                self._end('fall')
            elif distance <= self.REFLEX_M:
                self._end('reflex')
            elif touch:
                self._end('contact')
            elif ahead < -0.05 or gap > 0.95:
                self._end('clean')
            elif self.left <= 0:
                self._end('timeout')
            else:
                self.outcome = None
            if self.outcome in ('clean', 'timeout', 'fall'):
                self._finish()
            elif self.outcome:
                self.state, self.left = 'reflex', self.REFLEX_S
                if self.outcome == 'reflex' and self.teacher == 'paired' and not self.testing:
                    self.lesson_left = self.REFLEX_S
        elif self.left <= 0:
            self._finish()
        self.yaw = yaw
        if self.lessons and self.t >= self.lessons[0]:
            self.lessons.pop(0)
            self.lesson_left = self.REFLEX_S
        lesson = self.lesson_left > 0 and not self.testing
        self.lesson_left = max(0.0, self.lesson_left - self.dt)
        return lesson, (self.REFLEX_STEER if self.state == 'reflex' else 0.0)
