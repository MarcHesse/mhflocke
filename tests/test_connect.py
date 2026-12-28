"""Loose ends are connected: what a module computes is really read by the next one (#447).

    py -3.11 tests/test_connect.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 447
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train

SCENE = os.path.join(ROOT, 'creatures', 'bittle', 'scene.xml')


def world(change):
    """The Bittle scene after a change, compiled by MuJoCo."""
    import mujoco
    with open(SCENE, encoding='utf-8') as f:
        xml = change(f.read())
    path = os.path.join(os.path.dirname(SCENE), f'_test_connect_{os.getpid()}.xml')
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(xml)
        return mujoco.MjModel.from_xml_path(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


def names(model, kind):
    import mujoco
    n = {'body': (mujoco.mjtObj.mjOBJ_BODY, model.nbody), 'geom': (mujoco.mjtObj.mjOBJ_GEOM, model.ngeom)}[kind]
    return [mujoco.mj_id2name(model, n[0], i) or '' for i in range(n[1])]


def test_ball_is_in_the_world_and_rolls():
    import mujoco
    from src.body.terrain import inject_ball
    m = world(lambda x: inject_ball(x, pos=(0.5, 0.0, 0.12)))
    i = names(m, 'body').index('ball')
    assert abs(m.body_mass[i] - 0.3) < 1e-6
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[m.body_jntadr[i]]:][:4] = [0.5, 0.0, 0.12, 1.0]
    d.qvel[m.jnt_dofadr[m.body_jntadr[i]]] = 0.5
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert d.xpos[i][0] > 0.6 and abs(d.xpos[i][2] - 0.09) < 0.02, d.xpos[i]       # rolled, lies on the floor


def test_hills_are_in_the_world():
    from src.body.terrain import TerrainConfig, inject_terrain_geoms
    m = world(lambda x: inject_terrain_geoms(x, TerrainConfig(terrain_type='hilly_grassland', difficulty=0.3)))
    assert sum(n.startswith('hill_') for n in names(m, 'geom')) == 24


def test_ball_and_hills_together():
    from src.body.terrain import TerrainConfig, inject_ball, inject_terrain_geoms
    m = world(lambda x: inject_ball(inject_terrain_geoms(x, TerrainConfig(terrain_type='hilly_grassland', difficulty=0.3))))
    assert 'ball' in names(m, 'body') and 'hill_0' in names(m, 'geom')


def test_light_is_in_the_world():
    from src.body.terrain import inject_light
    assert 'light_target' in names(world(inject_light), 'body')


def test_a_scene_without_a_place_is_an_error():
    from src.body.terrain import inject_ball
    try:
        inject_ball('<nothing/>')
    except ValueError:
        return
    raise AssertionError('the ball vanished silently')


def test_concept_graph_sees_a_time_course():
    import torch
    from src.brain.synaptogenesis import Synaptogenesis, SynaptogenesisConfig
    snn = types.SimpleNamespace(config=types.SimpleNamespace(n_neurons=8))
    for copies, different in ((True, 5), (False, 1)):
        s, spikes = Synaptogenesis(SynaptogenesisConfig(), snn), torch.zeros(8, dtype=torch.bool)
        s.window_copies = copies
        for i in range(5):
            spikes.zero_()
            spikes[i] = True
            s.observe_spikes(spikes)
        assert len({tuple(x.tolist()) for x in s._spike_window}) == different


def test_near_obstacle_feels_worse():
    from src.brain.embodied_emotions import EmbodiedEmotions
    feel = []
    for extra in ({}, {'obstacle_distance': 0.05}):
        e = EmbodiedEmotions()
        for _ in range(50):
            v = e.update({'upright': 1.0, 'height': 0.09}, 0.1, 0.0, False, extra_data=extra).valence
        feel.append(v)
    assert feel[1] < feel[0] - 0.02, feel


def test_unknown_wire_is_refused():
    rc, out, _, _ = train('--wire', 'boredom,nonsense')
    assert rc != 0 and "unknown ['nonsense']" in out, out[-500:]


def test_all_wires_run():
    rc, out, _, _ = train('--wire', 'all')
    assert rc == 0 and 'WIRE behaviours:' in out, out[-1500:]


def watch(*extra):
    """A short real run with its planners watched: how often the brain asked its own, what it worked with."""
    import json
    import shutil
    import subprocess
    import tempfile
    code = """
import atexit, json, runpy, sys
from src.behavior.behavior_planner import BehaviorPlanner
from src.brain.cognitive_brain import CognitiveBrain
seen = {'asked': 0, 'pairs': [], 'brain': None}
ask, think = BehaviorPlanner.update, CognitiveBrain.process
def update(self, *a, **k):
    seen['asked'] += seen['brain'] is not None and self is seen['brain'].behavior_planner
    return ask(self, *a, **k)
def process(self, *a, **k):
    seen['brain'] = self
    r = think(self, *a, **k)
    pair = [getattr(self, 'loop_behavior', None), self._current_behavior]
    if pair not in seen['pairs']:
        seen['pairs'].append(pair)
    return r
BehaviorPlanner.update, CognitiveBrain.process = update, process
atexit.register(lambda: print('WATCH ' + json.dumps([seen['asked'], seen['pairs']])))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(os.path.dirname(SCENE), os.path.join(tmp, 'creatures', 'bittle'),
                        ignore=shutil.ignore_patterns('v043_*', 'brain'))
        cmd = [sys.executable, '-c', code, os.path.join(ROOT, 'scripts', 'train_baby.py'), '--creature-name', 'bittle',
               '--neural-cpg', '--fresh', '--scene', 'flat', '--snn-substeps', '4', '--steps', '900', *extra]
        r = subprocess.run(cmd, cwd=tmp, env=dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=ROOT),
                           capture_output=True, encoding='utf-8', errors='replace')
    line = [x for x in r.stdout.splitlines() if x.startswith('WATCH ')]
    assert r.returncode == 0 and line, (r.stdout + r.stderr)[-1500:]
    return json.loads(line[0][6:])


def test_one_planner():
    """With the switch the brain works with the behaviour of the drive loop and never asks its own planner."""
    asked, _ = watch()
    assert asked > 800, asked
    asked, pairs = watch('--wire', 'planner')
    assert asked == 0 and pairs and all(a == b for a, b in pairs), (asked, pairs)


def network(**wire):
    """The Bittle's network as train_baby builds it, small and still."""
    import torch
    from src.brain.snn_controller import SNNConfig, SNNController
    torch.manual_seed(1)
    snn = SNNController(SNNConfig(n_neurons=40))
    snn._izh_enabled[:] = True
    snn._all_izh = True
    snn.populations = {'granule_cells': torch.arange(20), 'motor_hidden': torch.arange(20, 40)}
    snn.protected_populations = {'granule_cells'}
    snn.neuromod_levels['ne'] = 0.0
    for k, v in wire.items():
        setattr(snn, k, v)
    return snn


def fired(snn, steps=1500, current=0.6):
    import torch
    n = torch.zeros(40)
    for _ in range(steps):
        n += snn.step(torch.full((40,), current)).float()
    return float(n[:20].sum()), float(n[20:].sum())


def test_serotonin_shortens_the_recovery():
    out = []
    for level in (0.1, 0.5, 0.9):
        snn = network(serotonin_ahp=0.5)
        snn.neuromod_levels['5ht'] = level
        out.append(fired(snn))
    plain = network()
    plain.neuromod_levels['5ht'] = 0.9
    assert out[0][1] < out[1][1] < out[2][1], out                # motor cortex: more serotonin, more spikes
    assert (snn._recovery_step()[:20] == snn._izh_d[:20]).all()   # cerebellum left out
    assert fired(plain) == out[1], out                           # resting level = without the switch


def test_golgi_control_reaches_the_granule_cells():
    out = []
    for thr in (0.5, 1.5):
        snn = network(golgi_current=0.3)
        snn._thresholds[:20] = thr
        snn.config.homeostatic_interval = 10 ** 9
        out.append(fired(snn))
    assert out[1][0] < out[0][0] and out[1][1] == out[0][1], out


def test_learning_progress_raises_exploration():
    from src.brain.drives import MotivationalDrives
    out = []
    for use in (False, True):
        d = MotivationalDrives()
        d.use_progress = use
        for _ in range(8000):
            s = d.compute_drive_strengths({'prediction_error': 0.2, 'learning_progress': 0.6, 'spatial_explored': 1.0})
        out.append(s.exploration)
    assert out[1] > out[0] + 0.1, out


def test_a_suggested_hypothesis_is_tried_and_judged():
    from src.brain.directed_learning import DirectedLearning
    d = DirectedLearning(eval_interval=1000, test_duration=1000)
    d.suggest('faster', 'freq_scale', 1.12, 0.9)
    d.suggest('smaller', 'amp_scale', 0.9, 0.5)
    seen, quality = [], {1000: 0.5, 2000: 0.6, 3000: 0.55, 4000: 0.55}
    for step, q in quality.items():
        a = d.evaluate_and_adapt(step, q, 1.0, [], [])['adaptation']
        seen.append(a and (a.hypothesis, a.successful))
    assert seen[:3] == [None, ('faster', True), ('smaller', False)], seen
    d.suggest('slower', 'freq_scale', 0.9, 0.5)                  # the queue stays open
    d.evaluate_and_adapt(5000, 0.5, 1.0, [], [])
    assert d._current_hypothesis.description == 'slower'


def test_a_held_skill_pulls_back_also_after_growth():
    import torch
    from src.brain.modular_skills import SkillRegistry
    snn = network()
    n = len(snn._weight_values)
    s = SkillRegistry(snn)
    s.begin_skill('walk')
    snn._eligibility = torch.ones(n)
    s.freeze_skill('walk')
    s.hold('walk')
    target = snn._weight_values.clone()
    keep = torch.arange(1, n)                                    # one synapse pruned, two grown
    snn._weight_indices = torch.cat([snn._weight_indices[:, keep], torch.tensor([[3, 4], [3, 4]])], dim=1)
    snn._weight_values = torch.cat([target[keep] + 0.5, torch.tensor([0.3, 0.3])])
    for _ in range(400):
        s.on_training_step()
    w = snn._weight_values
    assert torch.allclose(w[:-2], target[keep], atol=0.02) and torch.allclose(w[-2:], torch.tensor([0.3, 0.3]))


def test_another_dog_in_sight_is_company():
    from src.brain.cognitive_brain import CognitiveBrain
    b = types.SimpleNamespace(tom=None, n_motors=8, _tom_n_agents=0, _other_before=None,
                              emotions=types.SimpleNamespace(state=types.SimpleNamespace(valence=0.8)))
    CognitiveBrain.enable_tom(b)
    look = lambda i: [('dog1', 0.1, 1.0 - 0.0005 * i), ('dog2', 0.0, 1.4)]
    assert CognitiveBrain._company(b, [], {}) == {}
    first = CognitiveBrain._company(b, look(0), {})
    for i in range(1, 1200):
        last = CognitiveBrain._company(b, look(i), {})
    assert first['other_creature_visible'] and last['company'] > 0.6 and last['company'] > first['company'], (first, last)
    assert b.tom.mirror.get_prediction_confidence() > 0.5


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
