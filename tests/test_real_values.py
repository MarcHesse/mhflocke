"""Reported values are measured or missing, never invented (#461).

    py -3.11 tests/test_real_values.py        (also works with pytest)
"""

__version__ = "1.1"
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


def test_dream_leaves_the_logged_learning_signal_alone():
    """What the log reports is the waking network, also right after a dream (#463)."""
    dream = engine(0.4)
    snn = dream.creature_snn
    snn._last_pe, snn._last_reward_in, snn._last_combined, snn._last_modulator = 0.3, 0.1, -0.2, -0.25
    calls = snn._rstdp_calls
    dream.dream(20, replay_ratio=1.0)
    assert snn._rstdp_calls > calls, 'the dream does not learn, the test proves nothing'
    assert (snn._last_pe, snn._last_reward_in, snn._last_combined, snn._last_modulator) == (0.3, 0.1, -0.2, -0.25)


def test_overlay_writes_a_dash_for_missing_numbers():
    """No number may appear in the overlay that the log does not hold (#463)."""
    from src.viz import bittle_dashboard as dash
    said, text = [], dash.ImageDraw.ImageDraw.text
    dash.ImageDraw.ImageDraw.text = lambda self, xy, t, *a, **k: said.append(str(t))
    try:
        for name in [n for n in dir(dash) if n.startswith('_widget_')]:
            if name != '_widget_vision':        # shows "No target" and nothing else then
                getattr(dash, name)(300, 160, dash.Frame())
        numbers = [t for t in said if any(c.isdigit() for c in t)]
        assert len(said) > 40 and not numbers, numbers
        said.clear()
        dash._widget_pci(300, 160, dash.Frame(pci=0.25, c_level=7))
        assert '0.2500' in said and 'Level: 7' in said, said
    finally:
        dash.ImageDraw.ImageDraw.text = text


def test_no_display_claims_what_is_not_shown():
    """The gait is innate: nobody taught itself to walk, and no fixed text may say so (#463)."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    for folder in ('scripts', os.path.join('src', 'viz')):
        for name in ('render_bittle.py', 'render_insta_reel_bittle.py', 'train_baby.py', 'bittle_dashboard.py',
                     'flog_dashboard.html', 'bridge_live.html', 'dashboard_views.py'):
            path = os.path.join(root, folder, name)
            if os.path.exists(path):
                with open(path, encoding='utf-8') as f:
                    text = f.read().lower()
                for claim in ('taught itself', 'itself to walk', 'learns to walk', 'learned to walk',
                              'brain takes over', '>consciousness<', "'conscious'"):
                    assert claim not in text, (name, claim)


def test_signal_shares_follow_the_learning_rule():
    """Below its threshold the prediction error takes no part in learning (#465)."""
    from scripts.analyze_reward_gradient import signal_shares
    snn = SNNController(SNNConfig(n_neurons=4, connectivity_prob=1.0))
    snn.spikes[:] = 1.0

    def frame(reward, pe):
        snn.apply_rstdp(reward_signal=reward, prediction_error=pe)
        return snn.get_health()
    below = [frame(0.1, 0.04) for _ in range(100)]
    assert below[0]['snn_combined'] == 0.1 and below[-1]['snn_pe_branch_hits'] == 0
    assert signal_shares(below) == (100.0, 0.0, 0, 100)
    above = [frame(1.0, 0.2) for _ in range(100)]
    share_r, share_pe, hits, _ = signal_shares(above)
    assert hits == 100 and abs(share_r - 100 * 0.1 / 0.28) < 1e-6 and abs(share_pe - 100 * 0.18 / 0.28) < 1e-6
    both = signal_shares(below + above)
    assert both[2:] == (100, 200) and abs(both[0] - 100 * 0.2 / 0.38) < 1e-6


def reading(script, training, body=()):
    """Output of an analysis script for a log with exactly these frames."""
    import struct
    import subprocess
    import tempfile

    import msgpack
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    meta = msgpack.packb({})
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'training_log.bin')
        with open(path, 'wb') as f:
            f.write(b'FLOG' + bytes(3) + struct.pack('<I', len(meta)) + meta)
            for kind, frames in ((2, training), (4, body)):
                for frame in frames:
                    data = msgpack.packb(frame)
                    f.write(struct.pack('<dBI', 0.0, kind, len(data)) + data)
        return subprocess.run([sys.executable, os.path.join(root, 'scripts', script), path], capture_output=True,
                              encoding='utf-8', env=dict(os.environ, PYTHONIOENCODING='utf-8'), check=True).stdout


def test_reward_analysis_names_a_silent_branch():
    """No dominance and no 'both branches' where the prediction error never took part (#465)."""
    frame = {'learning_signal': 0.1, 'snn_reward_in': 0.1, 'snn_pe_in': 0.04, 'snn_pe_branch_hits': 0}
    out = reading('analyze_reward_gradient.py', [dict(frame, step=i, snn_rstdp_calls=i) for i in range(100)])
    assert 'share PE            : 0.0 %' in out and 'never fired' in out
    assert 'larger share' in out and 'prediction error has the larger' not in out and 'Both branches' not in out


def test_learning_is_judged_by_the_modulator():
    """A constant reward does not make the learning signal constant (#468)."""
    def out(errors, **extra):
        return reading('analyze_reward_gradient.py', [dict(
            step=i, learning_signal=0.1, snn_reward_in=0.1, snn_pe_in=pe, snn_modulator=0.01 - 0.9 * pe,
            snn_rstdp_calls=i, snn_pe_branch_hits=i, **extra) for i, pe in enumerate(errors)])
    varying = out([0.1, 0.2] * 50)
    assert 'reward is practically constant' in varying and 'modulator varies' in varying
    assert 'cannot' not in varying and 'eligibility traces' in varying
    assert 'modulator is practically constant' in out([0.2] * 100)
    assert 'changed in 0 of 99' in out([0.2] * 100, snn_weights_crc=7)


def test_repeated_log_lines_count_once():
    """Two learning calls logged fifty times each are two values, not a hundred (#468)."""
    out = reading('analyze_reward_gradient.py', [dict(
        step=i, learning_signal=0.1, snn_reward_in=0.1, snn_pe_in=0.2, snn_modulator=-0.17,
        snn_rstdp_calls=1 + i // 50, snn_pe_branch_hits=1 + i // 50) for i in range(100)])
    assert 'learning calls read : 2 ' in out and 'too few learning calls' in out


def test_missing_fields_are_not_filled_in():
    """No share, rate or threshold from a field the log does not hold (#468)."""
    out = reading('analyze_who_steers.py', [{'step': i, 'asym_cpg': 1.0, 'asym_snn': 0.1} for i in range(40)])
    assert 'NOT MEASURABLE' in out and 'asym_mixed in 40 frames' in out and 'share' not in out
    out = reading('analyze_who_steers.py', [{'step': i, 'asym_cpg': 1.0, 'asym_snn': 0.1, 'asym_mixed': 0.5}
                                            for i in range(40)])
    assert 'tumbles over the run: not in the log' in out and 'steering command is not in the log' in out
    out = reading('analyze_substrate_health.py', [{'step': i, 'snn_rate_med': 0.01, 'snn_rate_window': 150}
                                                  for i in range(20)])
    assert '0.000' not in out.split('Over time')[1].replace('0.0100', '') and '\u2014' in out


def test_steering_share_uses_the_damped_gait():
    """The mix is cpg * weight + correction, so the share is taken against cpg * weight (#467)."""
    frames = [{'step': i, 'asym_cpg': 1.0, 'asym_snn': 0.1, 'asym_mixed': 0.5} for i in range(10)]
    assert 'applied: 20.0%' in reading('analyze_who_steers.py', frames)


def test_homeostasis_gets_no_credit_it_did_not_earn():
    frame = {'snn_rate_window': 150, 'snn_rate_med': 0.05, 'snn_rate_mean': 0.05, 'snn_thr_p90': 1.0}
    frames = [dict(frame, step=i, snn_homeo_n=i) for i in range(20)]
    still = reading('analyze_substrate_health.py', [dict(f, snn_adapt_max=0.0) for f in frames])
    assert 'applied NOTHING' in still and 'not by homeostasis' in still and 'did apply' not in still
    assert 'not possible' in reading('analyze_substrate_health.py', frames)


def test_path_does_not_depend_on_the_log_interval():
    """A straight walk with a sway of the body is straight, however densely it is logged (#467)."""
    def out(every):
        body = [{'step': i, 'x': i * 1e-4, 'y': 0.01 * np.sin(2 * np.pi * i / 480)} for i in range(0, 9601, every)]
        return [l for l in reading('analyze_locomotion.py', [], body).splitlines() if 'straightness' in l]
    assert out(10) == out(20) and '1.000' in out(10)[0], out(10)


def test_learning_signal_is_logged_in_every_record():
    """Also right after the window of the firing rates was reset; rates without a window are absent (#469)."""
    snn = SNNController(SNNConfig(n_neurons=4, connectivity_prob=1.0))
    snn.apply_rstdp(reward_signal=0.1, prediction_error=0.2)
    empty = snn.get_health()
    assert empty['snn_rate_window'] == 0 and empty['snn_pe_in'] == 0.2 and 'snn_rate_mean' not in empty
    snn._homeostatic_step_count = 10
    assert set(snn.get_health()) - set(empty) == {'snn_rate_mean', 'snn_rate_med', 'snn_silent_frac', 'snn_sat_frac'}


def test_counters_count_from_the_start():
    """The first learning call must not drop out of the branch count (#469)."""
    out = reading('analyze_reward_gradient.py', [dict(
        step=i, learning_signal=0.1, snn_reward_in=0.1, snn_pe_in=0.2 if i == 1 else 0.0,
        snn_pe_branch_hits=1, snn_rstdp_calls=i) for i in range(1, 41)])
    assert 'PE branch  : 1  (2.5 %)' in out and 'never fired' not in out and 'Both branches occur' in out


def test_undefined_is_not_zero():
    """0/0 and the correlation with a constant have no value (#469)."""
    still = reading('analyze_who_steers.py', [
        {'step': i, 'asym_cpg': 0.0, 'asym_snn': 0.0, 'asym_mixed': 0.0} for i in range(40)])
    assert 'applied: not defined' in still and 'nan' not in still and 'correlation' not in still
    flat = reading('analyze_reward_gradient.py', [
        {'step': i, 'learning_signal': 0.1, 'pos_x': i * 1e-4, 'pos_y': 0.0} for i in range(100)])
    assert 'corr(v, R)            : not defined' in flat and 'lag-1 : not defined' in flat


def test_zero_does_not_vary():
    """A reward or modulator of 0 throughout is constant, one that swings around 0 is not (#470)."""
    def out(values):
        return reading('analyze_reward_gradient.py', [dict(
            step=i, learning_signal=v, snn_reward_in=v, snn_pe_in=0.0, snn_modulator=v,
            snn_rstdp_calls=i + 1, snn_pe_branch_hits=0) for i, v in enumerate(values)])
    zero = out([0.0] * 40)
    assert 'reward is practically constant' in zero and 'modulator is practically constant' in zero
    assert 'varies' not in zero and 'inf' not in zero and zero.count('not defined') >= 3
    swing = out([0.1, 0.1, -0.1, -0.1] * 10)
    assert 'reward varies' in swing and 'modulator varies' in swing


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
