"""
MH-FLOCKE -- Sleep (offline replay) v0.2.0
========================================
Replaces the periodic in-wake dream of DreamEngine when switched on
(CognitiveBrainConfig.sleep_enabled, train_baby --sleep). Default off: nothing
in this module runs and the 10k references stay bit-identical.

Why (Logbook #398-#400, #403, #404): DreamEngine.dream() runs in the middle of
waking behaviour every dream_interval brain steps, feeds raw sensor values into
the first input neurons (not the encoding the SNN sees awake), hallucinates
from random input, reports a placeholder prediction error of 0.0 and leaves
membrane and eligibility state disturbed for the next waking step.

What this does instead:
  * Wake buffer: every brain step stores the SNN input exactly as it went into
    snn.step(), the learning signal and prediction error exactly as they went
    into the plasticity rule, and whether the plasticity rule ran. Also raw
    sensors, motor command and (filled one step later) the next raw sensors,
    for the world model. Optional event value: obstacle distance.
  * Sleep: a pause between two brain steps; world time does not advance. The
    complete dynamic state of the SNN is saved (everything except the weights
    and the topology), and the torch random state too.
  * Replay: windows around events (obstacle close, large learning signal,
    large prediction error), in chronological order, up to a step budget. Each
    replayed brain step calls snn.step() with the stored input as often as
    awake (substeps), then the plasticity rule with the stored signal, under
    the same condition as awake. Eligibility and spike traces are cleared at
    the start of every window, so one window does not learn from another.
  * World model: trained on the stored transitions; its prediction error is
    measured on them before and after, and reported.
  * Consolidation of episodic memory and synaptogenesis runs in sleep.
  * After sleep the dynamic state of the brain SNN and of the world model's
    own SNN, and the torch random state, are restored, so sleep acts on the
    waking brain only through changed weights (brain SNN and world model).
    Measuring the world model is not free of side effects (predict() steps its
    SNN); that is why its state is saved and restored too. A state that no longer fits (topology changed) is reported and
    counted, never skipped silently.
  * No hallucination in this version: the brain has no access to the sensor
    encoder, so generated inputs could not be given in the SNN's own encoding.
    Either real or not at all (Logbook #394).
  * The buffer is emptied after each sleep and is not saved with the brain:
    what was not replayed is gone, like a short-term store.

Cerebellar populations stay protected as awake (protected_populations); the
cerebellum (CerebellarLearning) is not stepped or trained in sleep.
"""

__version__ = "0.2.0"
#   0.2.0 (27.12.2026, #450): no synapses grow or go while the replay runs. The clock of the network went on
#   there, so 10 to 60 grew in every sleep and the waking state no longer fitted (#406).
#   A world model that is read by the delta rule learns awake, every step; the replay brings cut pieces without
#   what came before them, which is what its trace holds. It is not trained on them.
__logbook__ = 404

import copy
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class SleepConfig:
    interval_steps: int = 30000        # brain steps between sleeps (60 world s at 0.002 s)
    replay_budget: int = 2500          # replayed brain steps per sleep at most
    window_before: int = 10            # steps before an event in a replay window
    window_after: int = 5              # steps after an event
    max_window: int = 64               # longest replayed piece (merged windows are cut)
    obstacle_event_m: float = 0.25     # obstacle closer than this (m) is an event
    signal_quantile: float = 0.9       # |learning signal| above this quantile of the buffer is an event
    pe_quantile: float = 0.9           # prediction error above this quantile is an event
    substeps: int = 1                  # snn.step() calls per brain step, as awake (creature.SNN_SUBSTEPS)
    restore_wake_state: bool = True
    train_world_model: bool = True


# Attributes of SNNController that are learned structure, not dynamic state.
# Everything else is saved before sleep and restored after it.
_KEEP_AFTER_SLEEP = {
    '_weight_values', '_weight_indices', '_dense_weights', '_dense_weights_dirty',
    'weights', '_n_synapses',          # sparse weight matrix and synapse count (snn_controller)
    'config', 'populations', 'neuron_types', 'device', 'dtype',
}


class SleepEngine:
    def __init__(self, snn, world_model, memory, synaptogenesis,
                 n_sensors: int, n_motors: int, config: Optional[SleepConfig] = None,
                 plasticity_rule=None):
        self.snn = snn
        self.world_model = world_model
        self.memory = memory
        self.synaptogenesis = synaptogenesis
        self.plasticity_rule = plasticity_rule
        self.n_sensors = n_sensors
        self.n_motors = n_motors
        self.config = config or SleepConfig()
        self._buf: deque = deque(maxlen=max(1, int(self.config.interval_steps)))
        self.stats = {'sleep_count': 0, 'sleep_replay_steps': 0, 'sleep_windows': 0,
                      'sleep_events': 0, 'sleep_dw': 0.0, 'sleep_wm_error_before': -1.0,
                      'sleep_wm_error_after': -1.0, 'sleep_restore_errors': 0,
                      'sleep_buffer': 0}

    # ------------------------------------------------------------------ wake
    def record(self, snn_input: torch.Tensor, signal: float, prediction_error: float,
               learned: bool, sensor: torch.Tensor, motor: torch.Tensor,
               obstacle_distance: float = -1.0):
        """One waking brain step. Called after the plasticity rule of that step."""
        s = sensor.detach().float().cpu().clone()
        if self._buf:
            prev = self._buf[-1]
            if prev['next_sensor'] is None:
                prev['next_sensor'] = s
        self._buf.append({
            'input': snn_input.detach().to(self.snn.dtype).cpu().clone(),
            'signal': float(signal),
            'pe': float(prediction_error),
            'learned': bool(learned),
            'sensor': s,
            'motor': motor.detach().float().cpu().clone(),
            'next_sensor': None,
            'obstacle': float(obstacle_distance),
        })
        self.stats['sleep_buffer'] = len(self._buf)

    # ----------------------------------------------------------------- sleep
    def _events(self) -> List[int]:
        buf = self._buf
        sig = np.array([abs(b['signal']) for b in buf])
        pe = np.array([b['pe'] for b in buf])
        sig_thr = float(np.quantile(sig, self.config.signal_quantile)) if len(sig) else np.inf
        pe_thr = float(np.quantile(pe, self.config.pe_quantile)) if len(pe) else np.inf
        ev = []
        for i, b in enumerate(buf):
            near = 0.0 <= b['obstacle'] < self.config.obstacle_event_m
            if near or (sig[i] > sig_thr and sig[i] > 0) or (pe[i] > pe_thr and pe[i] > 0):
                ev.append(i)
        return ev

    def _windows(self, events: List[int]) -> List[Tuple[int, int]]:
        n = len(self._buf)
        spans = []
        for i in events:
            a, b = max(0, i - self.config.window_before), min(n, i + self.config.window_after + 1)
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b))
            else:
                spans.append((a, b))
        # overlapping windows merge; a merged span longer than max_window is cut into
        # pieces, so a long eventful stretch cannot exceed the budget as one block
        mw = max(1, int(self.config.max_window))
        pieces = []
        for a, b in spans:
            for c in range(a, b, mw):
                pieces.append((c, min(b, c + mw)))
        spans = pieces
        # budget: the most recent windows first, then replay them in chronological order
        chosen, used = [], 0
        for a, b in reversed(spans):
            if used + (b - a) > self.config.replay_budget:
                continue
            chosen.append((a, b))
            used += b - a
        return sorted(chosen)

    @staticmethod
    def _save_state(snn) -> Dict:
        st = {}
        for k, v in vars(snn).items():
            if k in _KEEP_AFTER_SLEEP:
                continue
            if torch.is_tensor(v):
                if v.is_sparse:
                    raise RuntimeError(f'sleep: unexpected sparse tensor {k} in SNN state; '
                                       f'add it to _KEEP_AFTER_SLEEP if it is weight structure')
                st[k] = v.clone()
            elif isinstance(v, (int, float, bool, str, type(None))):
                st[k] = v
            elif isinstance(v, (dict, list, tuple, set)):
                st[k] = copy.deepcopy(v)
        st['__n_syn__'] = int(snn._weight_values.numel()) if getattr(snn, '_weight_values', None) is not None else 0
        return st

    def _restore_state(self, snn, st: Dict, label: str):
        n_syn = int(snn._weight_values.numel()) if getattr(snn, '_weight_values', None) is not None else 0
        topology_changed = n_syn != st['__n_syn__']
        for k, v in st.items():
            if k.startswith('__'):
                continue
            cur = getattr(snn, k, None)
            if torch.is_tensor(v) and torch.is_tensor(cur) and cur.shape != v.shape:
                # shape changed in sleep (topology): the saved state no longer fits
                self.stats['sleep_restore_errors'] += 1
                print(f'  [sleep] {label}: state {k} changed shape {tuple(v.shape)} -> {tuple(cur.shape)}, '
                      f'kept the sleep value (counted)', flush=True)
                continue
            setattr(snn, k, v)
        if topology_changed:
            self.stats['sleep_restore_errors'] += 1
            print(f'  [sleep] {label}: synapse count changed in sleep {st["__n_syn__"]} -> {n_syn} (counted)',
                  flush=True)
        # the alias pre/post trace must point at the restored single trace (snn_controller v0.5.2)
        if hasattr(snn, '_trace'):
            snn._pre_trace = snn._trace
            snn._post_trace = snn._trace
        snn._dense_weights_dirty = True

    def _wm_error(self, items) -> float:
        errs = []
        for b in items:
            if b['next_sensor'] is None:
                continue
            dev = self.world_model.device
            errs.append(self.world_model.get_prediction_error(
                b['sensor'][:self.n_sensors].to(dev), b['motor'][:self.n_motors].to(dev),
                b['next_sensor'][:self.n_sensors].to(dev)))
        return float(np.mean(errs)) if errs else -1.0

    def _clear_traces(self):
        if getattr(self.snn, '_eligibility', None) is not None:
            self.snn._eligibility.zero_()
        if getattr(self.snn, '_trace', None) is not None:
            self.snn._trace.zero_()

    def sleep(self) -> Dict:
        """Offline phase between two waking brain steps. Returns this sleep's numbers."""
        if not self._buf:
            raise RuntimeError('sleep with an empty wake buffer')
        cfg = self.config
        wm_snn = getattr(self.world_model, 'snn', None)
        if cfg.restore_wake_state:
            rng = torch.get_rng_state()
            state = self._save_state(self.snn)
            wm_state = self._save_state(wm_snn) if wm_snn is not None else None
        readout = getattr(self.world_model, 'readout', None)
        trace = readout['trace'].clone() if readout is not None else None
        w0 = self.snn._weight_values.clone() if self.snn._weight_values is not None else None
        buf = list(self._buf)
        events = self._events()
        windows = self._windows(events)
        replay_items = [buf[i] for a, b in windows for i in range(a, b)]

        nets = [n for n in (self.snn, wm_snn) if n is not None]
        grow = [n.config.synaptogenesis_interval for n in nets]
        for n in nets:
            n.config.synaptogenesis_interval = 0
        wm_before = self._wm_error(replay_items)
        n_replay = 0
        dev = self.snn.device
        for a, b in windows:
            self._clear_traces()
            for i in range(a, b):
                it = buf[i]
                x = it['input'].to(dev)
                for _ in range(max(1, int(cfg.substeps))):
                    self.snn.step(x)
                if it['learned']:
                    if self.plasticity_rule is not None:
                        self.plasticity_rule.apply(self.snn, reward=it['signal'])
                    else:
                        self.snn.apply_rstdp(reward_signal=it['signal'], prediction_error=it['pe'])
                n_replay += 1
        if cfg.train_world_model and readout is None:
            wdev = self.world_model.device
            for it in replay_items:
                if it['next_sensor'] is not None:
                    self.world_model.train_step(it['sensor'][:self.n_sensors].to(wdev),
                                                it['motor'][:self.n_motors].to(wdev),
                                                it['next_sensor'][:self.n_sensors].to(wdev))
        wm_after = self._wm_error(replay_items)
        for n, g in zip(nets, grow):
            n.config.synaptogenesis_interval = g
        consolidation = self.memory.consolidate()
        synapto = self.synaptogenesis.consolidate()

        dw = 0.0
        if w0 is not None and self.snn._weight_values is not None and w0.shape == self.snn._weight_values.shape:
            dw = float((self.snn._weight_values - w0).abs().sum())
        elif w0 is not None:
            self.stats['sleep_restore_errors'] += 1
            print('  [sleep] weight count changed in sleep, dw not measurable (counted)', flush=True)
        if cfg.restore_wake_state:
            self._restore_state(self.snn, state, 'brain SNN')
            if wm_state is not None:
                self._restore_state(wm_snn, wm_state, 'world model SNN')
            torch.set_rng_state(rng)
            if trace is not None:
                readout['trace'] = trace

        self._buf.clear()
        self.stats.update({'sleep_count': self.stats['sleep_count'] + 1, 'sleep_replay_steps': n_replay,
                           'sleep_windows': len(windows), 'sleep_events': len(events),
                           'sleep_dw': dw, 'sleep_wm_error_before': wm_before,
                           'sleep_wm_error_after': wm_after, 'sleep_buffer': 0})
        return dict(self.stats, consolidation=consolidation, synaptogenesis=synapto)
