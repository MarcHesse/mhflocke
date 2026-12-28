"""
MH-FLOCKE -- Autonomy: phase 8 (loop, senses, needs, goals, sleep, inner life) lives in the body
============================================================================================
27.12.2026, logbook #450. Switches: train_baby --wire needs,sleep,self.

The six modules of phase 8 were written for the chat program and were never connected to the
animal. Nothing of them is rebuilt here. AutonomousLoop still runs its own cycle

    circadian -> senses -> needs -> goals -> act

twice a second of world time. What used to be a sentence is now the body:

    senses   falls, being stuck, surprise and contradiction instead of files and uptime
    needs    curiosity wears off on new ground, boredom on doing something, tiredness only in sleep
    goals    a goal does not call a language model, it raises drives; planner, centres and emotion
             read those as before (drives.py)
    sleep    tiredness grows with waking and faster with moving (adenosine, Porkka-Heiskanen 1997),
             and the circadian module decides. The body rests; the network replays what it lived
             through (sleep.py); waking up early when something happens to the body
    self     the inner life module describes the present state and competes for attention with the
             other five modules. When it wins, the animal looks again at what it wants
"""
__version__ = "0.1.0"
__logbook__ = 450
__status__ = "neu"

import types

import torch

from src.brain.autonomous_drives import DriveSystem
from src.brain.autonomous_loop import AutonomousLoop, LoopMode
from src.brain.autonomous_sensors import Perception, SensorSystem
from src.brain.circadian import CircadianPhase, CircadianRhythm
from src.brain.goal_generator import AutonomousGoalGenerator
from src.brain.inner_life import InnerLifeMonitor

NEED = {'explore': 'curiosity', 'learn': 'boredom', 'deepen': 'knowledge', 'organize': 'order', 'improve': 'order',
        'sleep': 'fatigue'}
# what a goal of full priority adds to the drives of the body
WISH = {'explore': {'exploration': 0.4}, 'learn': {'play': 0.4, 'exploration': 0.2}, 'deepen': {'exploration': 0.3},
        'organize': {'comfort': 0.3}, 'improve': {'survival': 0.3}, 'sleep': {'comfort': 0.6}}
SURPRISE = 1.0                # prediction error of the world model as large as without any model


class Autonomy(AutonomousLoop):
    CYCLE_INTERVAL = 0.5      # seconds of world time
    HOLD_S = 30.0             # a goal is given up after this long

    def __init__(self, brain, dt, wake_minutes=10.0, sleep_minutes=1.5, parts=('needs', 'sleep', 'self')):
        self.brain, self.dt, self.parts = brain, float(dt), frozenset(parts)
        self.t, self.n = 0.0, 0
        self.every = max(1, round(self.CYCLE_INTERVAL / self.dt))
        clock = lambda: self.t
        body = types.SimpleNamespace(
            circadian=CircadianRhythm(wake_minutes, sleep_minutes, drowsy_minutes=wake_minutes / 15,
                                      wakeup_minutes=wake_minutes / 30, clock=clock),
            drives=DriveSystem(), sensors=SensorSystem(defaults=False, clock=clock),
            goal_generator=AutonomousGoalGenerator(clock=clock),
            goals=self, workspace=self, emotional=brain.emotions.state, consciousness_metrics=self)
        super().__init__(body)
        self.strict = True                       # an error in here ends the run, it is not counted and forgotten
        self.running, self.mode = True, LoopMode.AUTONOMOUS
        body.drives.drives['fatigue'].growth_rate = 0.0          # grows with waking and moving, see _tire
        for name, need, every_s in (('fall', self._feel_fall, 0.0), ('surprise', self._feel_surprise, 2.0),
                                    ('contradiction', self._feel_contradiction, 2.0)):
            body.sensors.register_sensor(name, need, every_s)
        self.inner = InnerLifeMonitor(body, clock=clock)
        self.inner.strict = True
        self.goal, self.since = None, 0.0
        self.wish, self.current_winner = {}, None
        self.fallen = self.blocked = False
        self.moving, self.explored, self.new_ground = 0.0, None, 0
        self.surprise, self.usual, self.dissonance = 0.0, 0.0, 0.0
        self.sleeps, self.woken, self.last_sleep = 0, 0, {}
        self.signal, self.reflections = None, 0

    # ---- once per step of the body ---------------------------------------------------------------------
    @property
    def asleep(self):
        return self.system.circadian.is_sleeping()

    def step(self, fallen, blocked, speed, explored):
        """fallen, blocked: bool; speed: 0..1, how much the animal moves; explored: function, share of the map visited."""
        self.t += self.dt
        self.n += 1
        self.fallen, self.blocked = self.fallen or bool(fallen), self.blocked or bool(blocked)
        self.moving += (float(speed) - self.moving) * 0.01
        self.surprise += (float(self.brain._prediction_error) - self.surprise) * 0.02
        self.usual += (float(self.brain._prediction_error) - self.usual) * 0.0005
        self.dissonance += (float(self.brain.consistency._last_dissonance) - self.dissonance) * 0.02
        if self.n % self.every:
            return
        if self.asleep and self.fallen:                          # something happened to the body
            self.woken += 1
            self._exit_dream()
        if not self.asleep:
            self._live(explored())
        self._run_cycle()
        if 'self' in self.parts:
            self._look_inside()
        self._forget()
        self.fallen = self.blocked = False

    def _live(self, explored):
        """What the body did satisfies its needs."""
        d = self.system.drives.drives
        if self.explored is not None and explored > self.explored:
            self.new_ground += 1
            d['curiosity'].satisfy(0.15)
            d['boredom'].satisfy(0.15)
        self.explored = max(explored, self.explored or 0.0)
        if self.moving > 0.3:
            d['boredom'].satisfy(0.01)
        if self.surprise < 0.9 * self.usual:                     # the world is understood better than usual
            d['knowledge'].satisfy(0.02)
        if self.dissonance < self.brain.consistency.MILD_THRESHOLD:
            d['order'].satisfy(0.02)
        wake = self.system.circadian.wake_duration
        d['fatigue'].increase(self.CYCLE_INTERVAL / wake * (0.6 + 0.6 * min(1.0, self.moving)))
        if 'sleep' in self.parts and d['fatigue'].level >= 1.0 and self.system.circadian.phase == CircadianPhase.WAKE \
                and not (self.fallen or self.blocked):
            self.system.circadian.force_sleep()
            self._enter_dream()

    def _forget(self):
        g = self.goal
        if g is None:
            self.wish = {}
            return
        need = self.system.drives.drives[NEED[g.goal_type]]
        if need.level < 0.3 or self.t - self.since > self.HOLD_S:
            g.completed = need.level < 0.3
            self.goal, self.wish = None, {}
        else:
            self.wish = {k: v * g.priority for k, v in WISH[g.goal_type].items()} if 'needs' in self.parts else {}

    # ---- senses ---------------------------------------------------------------------------------------------
    def _feel_fall(self):
        if self.fallen or self.blocked:
            return Perception('body', 'health_alert', {'fallen': self.fallen, 'blocked': self.blocked}, 0.9, self.t or 1e-9)

    def _feel_surprise(self):
        if self.surprise > SURPRISE:
            return Perception('world', 'curiosity', {'topic': 'surprise'}, min(1.0, 0.5 * self.surprise), self.t)

    def _feel_contradiction(self):
        if self.dissonance > self.brain.consistency.SEVERE_THRESHOLD:
            return Perception('body', 'health_alert', {'dissonance': self.dissonance}, 0.5, self.t)

    # ---- what AutonomousLoop calls --------------------------------------------------------------------------
    def _execute_goal(self, goal):
        """The strongest new goal. A running one is only replaced by a clearly stronger one."""
        if self.goal is not None and goal.priority < self.goal.priority + 0.15:
            return
        self.goal, self.since = goal, self.t
        self._actions_taken += 1
        self._log_action('goal', {'type': goal.goal_type, 'priority': goal.priority, 'drive': goal.source_drive})

    def _enter_dream(self):
        if 'sleep' not in self.parts:
            self.system.circadian.force_wake()
            return
        self.mode, self.goal, self.wish = LoopMode.DREAM, None, {}
        self.sleeps += 1
        self.last_sleep = self.brain.sleep()
        self.system.drives.signal_action('sleep')
        self.system.drives.drives['fatigue'].level = 0.0
        print(f'  [SLEEP] {self.t:.0f} s: asleep, {self.last_sleep["sleep_replay_steps"]} steps replayed around '
              f'{self.last_sleep["sleep_events"]} events', flush=True)
        self._log_action('sleep', dict(self.last_sleep))

    def _exit_dream(self):
        self.mode = LoopMode.AUTONOMOUS
        self.system.circadian.force_wake()
        self.system.circadian._sleep_pressure = 0.0
        print(f'  [SLEEP] {self.t:.0f} s: awake', flush=True)
        self._log_action('wake', {})

    # ---- inner life -------------------------------------------------------------------------------------------
    def _look_inside(self):
        winner = self.brain._gwt_winner
        self.current_winner = types.SimpleNamespace(content=winner, source=winner)
        if winner == 'self' and self.goal is not None:           # looking at itself: is this still what I want?
            self.reflections += 1
            name, level = self.system.drives.get_dominant_drive()
            if NEED[self.goal.goal_type] != name and level > self.goal.priority:
                self.goal, self.wish = None, {}
                self.system.goal_generator._last_generation = -1e9
        self.signal = None                                       # set again by nominate(), if there is something to say
        self.inner.observe_and_nominate()

    def nominate(self, content, source, broadcast_type, salience):
        """InnerLifeMonitor hands its observation to the workspace: here the sixth module of the GWT bridge."""
        s = self.inner.history[-1]
        self.signal = torch.tensor([abs(s.valence), s.arousal, s.drive_level, s.loop_depth / 3.0], dtype=torch.float32) * salience

    def get_active_goals(self):
        return [types.SimpleNamespace(description=self.goal.description, progress=0.0)] if self.goal else []

    @property
    def level(self):
        return self.brain._consciousness_level

    def compute_level(self):
        return self.level

    def state(self):
        c = self.system.circadian
        return {'phase': c.phase.value, 'goal': self.goal.goal_type if self.goal else '', 'sleeps': self.sleeps, 'woken': self.woken,
                'needs': {k: round(v.level, 3) for k, v in self.system.drives.drives.items()}, 'wish': dict(self.wish),
                'reflections': self.reflections, 'surprise': round(self.surprise, 3)}
