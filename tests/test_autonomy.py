"""Modules do the job they were built for, and phase 8 lives in the body (#450).

    py -3.11 tests/test_autonomy.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 450
import os
import re
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train


def signals(n_cells=8):
    import torch
    return {k: torch.full((n_cells,), v) for k, v in dict(sensory=0.5, motor=0.05, error=0.01).items()}


def test_world_model_learns_what_comes_next():
    import torch
    from src.brain.world_model import SpikingWorldModel, WorldModelConfig
    torch.manual_seed(0)
    wm = SpikingWorldModel(WorldModelConfig(n_input=6, n_hidden=80, n_output=4))
    wm.enable_readout()
    see = lambda t: torch.tensor([0.5 + 0.4 * np.sin(t / 20 + p) for p in range(4)], dtype=torch.float32)
    err = [wm.train_step(see(t), torch.tensor([np.sin(t / 20), np.cos(t / 20)], dtype=torch.float32), see(t + 1)) for t in range(4000)]
    assert np.mean(err[-500:]) < 0.3, np.mean(err[-500:])              # 1 = no better than "all stays as it is"


def test_attention_goes_to_what_is_unusual_and_stays_there():
    from src.brain.gwt_bridge import GlobalWorkspaceBridge, GWTBridgeConfig, GWTModule
    g = GlobalWorkspaceBridge(GWTBridgeConfig(n_neurons=8))
    g.relative = True
    for n in signals():
        g.register_module(GWTModule(n, 8))
    rng = np.random.default_rng(0)
    won = []
    for t in range(3000):
        s = {k: v * (1 + 0.05 * rng.normal()) for k, v in signals().items()}
        if t >= 2500:
            s['error'] = s['error'] * 3                                # still the weakest of all, but unusual
        won.append(g.step(s)['winning_module'])
    assert np.mean([w == 'error' for w in won[2600:2700]]) > 0.95


def test_a_concept_calls_up_the_cells_it_was_made_of():
    import torch
    from src.brain.synaptogenesis import PatternExtractor
    n = 200
    seen = torch.zeros(20, n)
    seen[:, 120:130] = 1.0
    x = PatternExtractor(n, 64)
    back = (x._projection.T @ x.extract(seen)).clamp(min=0)
    own = back[120:130].mean()
    assert own > 3 * (back.sum() - back[120:130].sum()) / (n - 10), own
    from src.brain.synaptogenesis import Synaptogenesis
    assert Synaptogenesis.completes is False


def olive(n=2):
    from src.brain.cerebellar_learning import CerebellarConfig, InferiorOlive
    c = CerebellarConfig()
    c.n_purkinje = 2 * n
    o = InferiorOlive(n, c)
    o.own_joints = True
    return o


def test_forward_model_learns_the_servo_and_reports_only_the_unexpected():
    rng = np.random.default_rng(1)
    for gain, fires in ((1.0, True), (0.0, False)):
        o, q, dq = olive(), np.zeros(2), np.zeros(2)
        quiet = 0.0
        for t in range(6000):
            target = 0.4 * np.sin(t / 60 + np.arange(2))
            d = dict(joint_angles_by_motor=q.copy(), joint_targets=target, forward_model_gain=gain)
            cf = np.zeros(4)
            o._accumulate_forward_model(d, True, cf)
            if t > 4000:
                quiet += cf.max() > 0
            dq = 0.05 * (target - q) + 0.6 * dq + 1e-5 * rng.normal(size=2)
            q = q + dq
        q = q + np.array([0.05, 0.0])                                  # something pushes the first joint
        cf = np.zeros(4)
        o._accumulate_forward_model(dict(joint_angles_by_motor=q, joint_targets=target, forward_model_gain=gain), True, cf)
        assert quiet < 400, quiet                                      # rarely without a reason
        assert (cf[1] > 0.3) == fires and cf[2:].max() < 0.2, cf        # its own fibre, and not in a newborn


def life(**kw):
    """The autonomy with a stand-in for the brain; everything it reads of a brain is here."""
    import torch
    from src.brain.autonomy import Autonomy
    slept = []
    brain = types.SimpleNamespace(
        emotions=types.SimpleNamespace(state=types.SimpleNamespace(valence=0.3, arousal=0.2)), _prediction_error=0.1, _gwt_winner='motor',
        _consciousness_level=3, consistency=types.SimpleNamespace(_last_dissonance=0.1, MILD_THRESHOLD=0.3, SEVERE_THRESHOLD=0.7),
        sleep=lambda: slept.append(1) or {'sleep_replay_steps': 10, 'sleep_events': 2, 'sleep_restore_errors': 0})
    return Autonomy(brain, 0.05, **kw), brain, slept


def test_needs_become_goals_and_goals_raise_drives():
    from src.brain.drives import MotivationalDrives
    a, _, _ = life(wake_minutes=60)
    seen = set()
    for i in range(int(60 / 0.05)):                                    # a minute in which nothing new is found
        a.step(False, False, 0.0, lambda: 0.1)
        if a.goal:
            seen.add(a.goal.goal_type)
            assert a.wish
    assert seen & {'explore', 'learn'}, seen
    quiet, wants = MotivationalDrives(), MotivationalDrives()
    for _ in range(300):
        quiet.compute_drive_strengths({'prediction_error': 0.5})
        wants.compute_drive_strengths({'prediction_error': 0.5, 'needs': {'exploration': 0.3, 'play': 0.3}})
    assert wants.state.exploration > quiet.state.exploration + 0.2 and wants.state.play > quiet.state.play + 0.2


def test_new_ground_satisfies_curiosity():
    still, going = life(wake_minutes=60)[0], life(wake_minutes=60)[0]
    for i in range(int(40 / 0.05)):
        still.step(False, False, 0.0, lambda: 0.1)
        going.step(False, False, 1.0, lambda: 0.1 + i * 1e-4)
    need = lambda a: a.system.drives.drives['curiosity'].level
    assert need(going) < 0.4 < need(still), (need(going), need(still))


def test_tired_sleeps_wakes_and_moving_makes_tired_sooner():
    first = {}
    for speed in (0.0, 1.0):
        a, _, slept = life(wake_minutes=2.0, sleep_minutes=0.5)
        t = 0
        while not a.asleep:
            a.step(False, False, speed, lambda: 0.1)
            t += 1
            assert t < 1e5
        first[speed] = a.t
        assert len(slept) == 1
        while a.asleep:
            a.step(False, False, 0.0, lambda: 0.1)
        assert 20 < a.t - first[speed] < 40 and a.system.drives.drives['fatigue'].level < 0.05
    assert first[1.0] < first[0.0], first


def test_a_fall_ends_the_sleep():
    a, _, _ = life(wake_minutes=0.5, sleep_minutes=5.0)
    while not a.asleep:
        a.step(False, False, 1.0, lambda: 0.1)
    a.step(True, False, 0.0, lambda: 0.1)
    for _ in range(12):
        a.step(False, False, 0.0, lambda: 0.1)
    assert not a.asleep and a.woken == 1


def test_looking_inside_reads_the_real_state_and_asks_for_attention():
    a, brain, _ = life(wake_minutes=60)
    for _ in range(40):
        a.step(False, False, 0.5, lambda: 0.1)
    s = a.inner.history[-1]
    assert (s.valence, s.arousal, s.consciousness_level, s.current_thought) == (0.3, 0.2, 3, 'motor') and s.dominant_drive
    assert a.signal is not None and float(a.signal.max()) > 0
    del brain.consistency                                              # a part that is missing ends the run
    try:
        for _ in range(40):
            a.step(False, False, 0.5, lambda: 0.1)
    except AttributeError:
        return
    raise AssertionError('the error was swallowed')


def test_sleep_gives_the_network_back_as_it_was():
    import torch
    from src.brain.sleep import SleepConfig, SleepEngine
    from src.brain.snn_controller import SNNConfig, SNNController
    from src.brain.world_model import SpikingWorldModel, WorldModelConfig
    torch.manual_seed(0)
    snn = SNNController(SNNConfig(n_neurons=60, synaptogenesis_interval=50))
    snn.define_population('a', torch.arange(60))
    snn.connect_populations('a', 'a', prob=0.2, weight_range=(0.2, 0.8))
    nothing = types.SimpleNamespace(consolidate=lambda: {})
    wm = SpikingWorldModel(WorldModelConfig(n_input=6, n_hidden=20, n_output=4))
    wm.snn.config.synaptogenesis_interval = 7                           # measuring it is a use of its clock, too
    e = SleepEngine(snn, wm, nothing, nothing, 4, 2, SleepConfig(interval_steps=400))
    for t in range(400):
        x = torch.rand(60) * 3
        snn.step(x)
        snn.apply_rstdp(reward_signal=0.5)
        e.record(x, float(t % 40 == 0), 0.1, True, torch.rand(4), torch.rand(2))
    v, w = snn.V.clone(), snn._weight_values.clone()
    r = e.sleep()
    assert r['sleep_replay_steps'] > 50 and r['sleep_restore_errors'] == 0, r
    assert torch.equal(snn.V, v) and snn.config.synaptogenesis_interval == 50
    assert snn._weight_values.shape == w.shape and not torch.equal(snn._weight_values, w)     # the same synapses, other weights


def test_whole_animal_feels_its_body_sleeps_and_wakes():
    # the arguments of the arena, short days
    code, text, _, body = train('--snn-substeps', '6', '--snn-io', 'hardware', '--snn-io-encoding', 'onoff', '--no-llm', '--wire', 'all',
                                '--wake-minutes', '0.07', '--sleep-minutes', '0.02', steps=4500)
    assert code == 0, text[-1500:]
    assert {'wake', 'sleep'} <= {b['auto_phase'] for b in body} and max(b['need_fatigue'] for b in body) > 0.5
    assert '[SLEEP]' in text and 'awake' in text, text[-1500:]
    assert re.search(r'Autonomy: [1-9]\d* sleeps', text) and 'changed shape' not in text, text[-1500:]


def test_switches():
    code, text, _, _ = train('--wire', 'self', steps=10)
    assert code != 0 and 'needs attention' in text, text[-300:]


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
