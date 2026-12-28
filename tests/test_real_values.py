"""Reported values are measured or missing, never invented (#461).

    py -3.11 tests/test_real_values.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 461

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.brain.embodied_metacognition import EmbodiedMetacognition
from src.brain.snn_controller import SNNConfig, SNNController
from src.brain.world_model import DreamEngine, SpikingWorldModel, WorldModelConfig


def engine(shift):
    """A dream engine whose world model always says 0.5; the world always answers 0.5 + shift."""
    torch.manual_seed(1)
    np.random.seed(1)
    model = SpikingWorldModel(WorldModelConfig(n_input=6, n_hidden=20, n_output=4, device='cpu'))
    model.predict = lambda sensor, motor: torch.full((4,), 0.5)
    dream = DreamEngine(model, SNNController(SNNConfig(n_neurons=30, device='cpu')))
    for _ in range(50):
        dream.record_experience(torch.full((4,), 0.5 + shift), torch.zeros(2), 0.0)
    return dream


def test_dream_error_is_measured():
    for shift in (0.0, 0.1, 0.4):
        got = engine(shift).dream(40, replay_ratio=1.0)['mean_prediction_error']
        assert abs(got - shift ** 2) < 1e-5, (shift, got)


def test_dream_without_replay_reports_nothing():
    assert engine(0.4).dream(10, replay_ratio=0.0)['mean_prediction_error'] is None


def test_newest_experience_has_no_successor():
    dream = engine(0.4)
    dream.clear_buffer()
    dream.record_experience(torch.zeros(4), torch.zeros(2), 0.0)
    assert dream.dream(10, replay_ratio=1.0)['mean_prediction_error'] is None


def test_integration_level_needs_measured_steps():
    """Modules that merely exist are not enough: a bad world model stays on level 1."""
    present = dict.fromkeys(('world_model', 'body_schema', 'emotions', 'memory', 'drives', 'consistency',
                             'synaptogenesis', 'theory_of_mind', 'behavior_planner', 'dream_engine'), True)
    bad, good = EmbodiedMetacognition(), EmbodiedMetacognition()
    for _ in range(60):
        b = bad.assess_situation(1.0, 0.0, 1.0, modules_active=present, behavior_count=5, skill_count=2)
        g = good.assess_situation(0.01, 0.0, 1.0, modules_active=present, behavior_count=5, skill_count=2)
    assert b['consciousness_level'] == 1 and g['consciousness_level'] == 11


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    bad = 0
    for f in tests:
        try:
            f()
            print('PASS', f.__name__)
        except Exception as e:
            bad += 1
            print('FAIL', f.__name__, type(e).__name__, e)
    print(f'{len(tests) - bad} of {len(tests)} passed')
    sys.exit(bad > 0)
