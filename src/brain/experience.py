"""
MH-FLOCKE -- experience: what went well, what did not, and what follows from it
==============================================================================
27.12.2026, logbook #451. Switch: train_baby --wire experience.

The meta-learning loop (EpisodeAnalyzer, StrategyAdapter, CuriosityExplorer) was built for the search
for light and saw nothing outside that scene. Here the same modules get the life in the yard:

    reached      the wanted thing is there                 -> event 'found'
    given up     the animal was frustrated with it         -> event 'missed'
    pid scale    how sharply it turns towards its heading  -> ActionCentres.zeal
    run length   how long it keeps trying                  -> ActionCentres.patience
    exploration  bias and curiosity of the explorer        -> exploration drive

Nothing is analysed or adapted here; that is done by the three modules.
"""
import math

__version__ = "0.1.0"     # module version (MAJOR.MINOR.PATCH)
__logbook__ = 451
__status__ = "neu"


class Experience:
    PUSH = 0.4                              # largest share of the explorer in the exploration drive, up or down

    def __init__(self, analyzer, adapter, explorer):
        self.analyzer, self.adapter, self.explorer = analyzer, adapter, explorer
        self.run0 = float(adapter.params['rt_run_duration'])
        self.was_at, self.frustrated, self.left, self.last = None, 0, {}, 0
        self.found = self.missed = 0
        self.yaw, self.turned = None, 0.0

    def watch(self, centres, step, context):
        """context: function giving the values of this moment, called only if something happened."""
        self.turned += abs(centres.yaw - self.yaw) if self.yaw is not None else 0.0
        self.yaw = centres.yaw
        at = centres.target if centres.target in centres.here else None
        if at is not None and at != self.was_at:
            self.found += 1
            self._tell('found', step, context)
        self.was_at = at
        gave_up = any(self.left.get(k) != t for k, t in centres.aside.items())
        if gave_up or centres.frustrations > self.frustrated:
            self.missed += 1
            self._tell('missed', step, context)
        self.left, self.frustrated = dict(centres.aside), centres.frustrations

    def _tell(self, kind, step, context):
        self.analyzer.record_event(kind, {**context(), 'steps_since_last': step - self.last,
                                           'cumulative_turn': math.degrees(self.turned)}, step=step)
        self.last, self.turned = step, 0.0

    def push(self):
        """Curious explorer or a bias learned from the episodes: more exploration, otherwise less."""
        x = 2.0 * (self.explorer.get_exploration_drive() - 0.5) + self.adapter.get_exploration_bias()
        return self.PUSH * max(-1.0, min(1.0, x))

    def adapt(self, centres):
        centres.zeal = self.adapter.get_pid_kp_scale()
        centres.patience = self.adapter.params['rt_run_duration'] / self.run0
