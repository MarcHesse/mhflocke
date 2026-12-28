"""Everything that was planned is connected (#451).

    py -3.11 tests/test_whole.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 451
import json
import math
import os
import re
import sys
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

from test_after_effect import train

ARENA = ['--snn-io', 'hardware', '--snn-io-encoding', 'onoff', '--cb-output', 'pf', '--head-sensor', '--lock-neck']


def bittle():
    import mujoco
    m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, 'creatures', 'bittle', 'scene_mhflocke.xml'))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    return mujoco, m, d


def test_the_bittle_feels_the_feet_that_stand():
    from src.body import bittle as b
    from src.brain.terrain_reflex import FootContactSensor
    mujoco, m, d = bittle()
    f = FootContactSensor()
    f.initialize(m)
    f.update(m, d, 0)
    assert not f.contacts.any()                            # what it felt before: nothing
    f.feel_with(m, b.FOOT_BODIES)
    for _ in range(400):
        mujoco.mj_step(m, d)
    f.update(m, d, 1)
    assert f.contacts.all() and f.forces.min() > 0, (f.contacts, f.forces)
    # the leg names are right: FL is in front and on the left
    at = np.array([d.body(n).xpos[:2] - d.qpos[:2] for n in b.FOOT_BODIES])
    assert (at[:2, 0] > 0).all() and (at[2:, 0] < 0).all() and (at[[0, 2], 1] > 0).all() and (at[[1, 3], 1] < 0).all(), at


def test_leg_order_reaches_the_right_joints():
    from src.body import bittle as b
    _, m, _ = bittle()
    names = [m.joint(m.actuator_trnid[a, 0]).name for a in b.LEG_ACTUATORS]
    assert [n[2:4] for n in names] == ['lf', 'lf', 'rf', 'rf', 'lr', 'lr', 'rr', 'rr'] or \
        [''.join(sorted(n[2:4])) for n in names] == ['fl', 'fl', 'fr', 'fr', 'lr', 'lr', 'rr', 'rr'], names
    out = b.from_leg_order(np.array([1.0, 0, 0, 0, 0, 0, 1.0, 0]))        # FL hip and RR hip
    assert out[2] == 1.0 and out[4] == -1.0 and np.count_nonzero(out) == 2, out


def test_nose_up_is_uphill():
    from src.body.mujoco_world import MuJoCoWorld
    from src.brain.terrain_reflex import TerrainReflex
    a = -0.3                                               # turned around y so that the nose points up
    q = np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])
    nose = 2 * (q[1] * q[3] - q[0] * q[2])                 # z of the forward axis
    pitch = MuJoCoWorld._quat_to_euler(q)[1]
    assert nose > 0 and pitch < 0                          # the angle is negative when the nose goes up
    r = TerrainReflex(n_actuators=8)
    r.for_small_body()
    for _ in range(4000):
        r.compute({'orientation_euler': np.array([0.0, pitch, 0.0])})
    assert r._pitch_ema > 0.25 and r.freq_scale < 0.95 < 1.05 < r.amp_scale, (r._pitch_ema, r.freq_scale, r.amp_scale)


def test_level_ground_is_no_slope():
    from src.brain.terrain_reflex import TerrainReflex
    size = {}
    for small in (False, True):
        r = TerrainReflex(n_actuators=8)
        if small:
            r.for_small_body()
        x = []
        for t in range(8000):                              # a trot with more weight on the front legs
            down = np.array([1, 0, 0, 1]) if t // 120 % 2 else np.array([0, 1, 1, 0])
            c = r.compute({'orientation_euler': np.array([0.0, 0.01, 0.0]), 'foot_contacts': down > 0,
                           'foot_forces': down * np.array([1.6, 1.6, 0.9, 0.9])})
            x.append(np.abs(c).max())
        size[small] = float(np.mean(x[5000:]))
    assert size[True] < 0.2 * size[False], size


def test_a_lame_leg_is_noticed_and_the_others_try():
    rc, out, _, _ = train(*ARENA, '--wire', 'limbs', '--leg-damage', 'RL', steps=4100)
    assert rc == 0, out[-1500:]
    assert re.search(r'\[BODY\] RL is dead', out) and not re.search(r'\[BODY\] (FL|FR|RR) is dead', out), \
        [x for x in out.split('\n') if 'BODY' in x]
    assert re.search(r'\[LEARN\] Testing: (FL|FR|RR) amplitude', out)
    from src.body.opencat_controller import OpenCatController
    a, b = OpenCatController('stride'), OpenCatController('stride')
    b._leg_amplitude_scale = [1.0, 1.4, 1.0, 1.0]          # FR
    for c in (a, b):
        c.set_gait('trF')
    x = np.array([[c.compute(0.002) for c in (a, b)] for _ in range(1500)])[700:]
    more = np.ptp(x[:, 1], axis=0) / np.ptp(x[:, 0], axis=0)
    assert np.allclose(more[:2], 1.4, atol=0.05) and np.allclose(more[2:], 1.0, atol=0.01), more


def test_a_sound_dog_has_no_dead_leg_even_when_it_stands():
    rc, out, stats, _ = train(*ARENA, '--whole', '--yard', steps=5000)
    assert rc == 0, out[-1500:]
    assert 'foot sensors none' in out                      # no sense that the real Bittle does not have (#389)
    assert not any(b.get(k) for b in stats for k in ('foot_FL', 'foot_FR', 'foot_RL', 'foot_RR'))
    assert '*** LIMBS' in out and 'PLACE MEMORY' in out and 'ACTION CENTRES' in out and 'COURSE ZONE' in out
    assert not re.search(r'\[BODY\] \w+ is dead', out), [x for x in out.split('\n') if 'BODY' in x]


def test_without_reporting_servos_the_brain_knows_only_its_commands():
    from src.body.mujoco_creature import MuJoCoCreature
    mujoco, m, d = bittle()
    seen = []
    for bend in (0.0, 0.4):                                # the legs stand elsewhere, the command is the same
        d.qpos[-8:] = bend
        c = types.SimpleNamespace(world=types.SimpleNamespace(n_actuators=8, _model=m, _data=d), _qpos_offset=len(d.qpos) - 8,
                                  brain=types.SimpleNamespace(sense_map=None), _honest_body=True, _no_angles=True)
        seen.append(MuJoCoCreature._extract_raw_sensors_hardware(c, {}))
        c._no_angles = False
        seen.append(MuJoCoCreature._extract_raw_sensors_hardware(c, {}))
    assert seen[0] == seen[2] and seen[1] != seen[3]
    rc, out, _, _ = train(*ARENA, '--whole', '--leg-damage', 'RL', steps=2500)
    assert rc == 0, out[-1500:]
    assert 'limb monitor off' in out and '[BODY]' not in out   # it cannot know that a leg is lame, so it does not claim to


def test_with_reporting_servos_it_finds_the_lame_leg():
    from src.body.bittle import FEELS
    assert 'joints' not in FEELS and 'feet' not in FEELS       # the Bittle itself has neither (#453, #389)
    rc, out, _, _ = train(*ARENA, '--whole', '--joint-feedback', '--leg-damage', 'RL', steps=2500)
    assert rc == 0, out[-1500:]
    found = set(re.findall(r'\[BODY\] (\w+) is dead', out))
    assert 'limb monitor on' in out and found == {'RL'}, found
    assert 'foot sensors none' in out                          # the rest of the body stays honest


def test_the_gait_is_rated_by_the_inertial_sensor():
    from src.brain.gait_quality import GaitQualityAnalyzer
    g, rating = GaitQualityAnalyzer(), []
    for rhythm, upright in ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (9.0, 1.0)):
        for i in range(200):                                   # the commands are the same every time
            g.update(np.sin(np.arange(12) + i / 10), 0.09, None)
        g.analyze()
        g.feel(rhythm, upright)
        rating.append((g.stats()['gait_quality'], g.stats()['gait_periodicity']))
    assert rating == [(0.0, 0.0), (0.5, 0.0), (1.0, 1.0), (1.0, 1.0)], rating


def cerebellum(seed=0):
    import torch
    from src.brain.cerebellar_learning import CerebellarConfig, CerebellarLearning
    from src.brain.snn_controller import SNNConfig, SNNController
    torch.manual_seed(seed)
    snn = SNNController(SNNConfig(n_neurons=60, connectivity_prob=0.0))
    pops = dict(input=range(0, 10), granule_cells=range(10, 30), golgi_cells=range(30, 34), purkinje_cells=range(34, 42),
                dcn=range(42, 50), motor_hidden=range(50, 60))
    for k, v in pops.items():
        snn.define_population(k, torch.tensor(list(v)))
        snn.set_izhikevich_params(k, a=0.02, b=0.2, c=-65, d=8)
    snn.set_izhikevich_params('purkinje_cells', a=0.02, b=0.2, c=-50, d=2)
    snn.set_izhikevich_params('dcn', a=0.03, b=0.25, c=-52, d=0)
    snn.connect_populations('input', 'granule_cells', 0.3)
    c = CerebellarConfig()
    c.n_purkinje = c.n_dcn = 8
    cb = CerebellarLearning(snn, 4, c)
    cb.set_populations(*(snn.populations[k] for k in ('input', 'granule_cells', 'golgi_cells', 'purkinje_cells', 'dcn')))
    return snn, cb


def test_purkinje_cells_fire_and_silence_their_nucleus():
    import torch
    snn, cb = cerebellum()
    before = snn._n_synapses
    cb.wake_cells()
    made = snn._n_synapses
    assert made > before
    cb.wake_cells()
    assert snn._n_synapses == made                         # a resumed brain does not get them twice
    cortex = torch.zeros(60)
    cortex[50:] = 0.3                                      # it is awake, but silent on its own
    rate = {}
    for drive in (0.5, 2.0):                               # half and twice the usual
        n = torch.zeros(60)
        cb._usual_drive, cb._gaba = 0.01, None
        for t in range(500):
            s = torch.zeros(60)
            for _ in range(6):
                s += snn.step(cortex).float()
            cb._drive_cells(torch.full((8,), 0.01 * drive), s[cb._pop_pkc] / 6)
            n += s if t >= 100 else 0
        rate[drive] = [float(n[a:b].mean()) / 2.4 for a, b in ((34, 42), (42, 50), (50, 60))]
    assert rate[2.0][0] > 1.5 * rate[0.5][0] > 0, rate     # more drive, more Purkinje spikes
    assert rate[2.0][1] < 0.6 * rate[0.5][1], rate         # and fewer from the nucleus
    assert rate[0.5][2] > rate[2.0][2], rate               # the cortex hears it


def experience():
    from src.brain.curiosity_hypothesis import CuriosityExplorer
    from src.brain.episode_analyzer import EpisodeAnalyzer
    from src.brain.experience import Experience
    from src.brain.strategy_adapter import StrategyAdapter
    s = StrategyAdapter(confidence_threshold=0.5)
    s.params['rt_run_duration'] = 40.0
    return Experience(EpisodeAnalyzer(4, 200, 0.5), s, CuriosityExplorer())


def test_the_yard_teaches_the_strategy():
    x = experience()
    c = types.SimpleNamespace(yaw=0.0, target='a', here=set(), aside={}, frustrations=0, zeal=1.0, patience=1.0)
    for i in range(24):                                    # it gets there when it walks straight towards the thing
        good = i % 2 == 0
        c.yaw += 0.3
        c.here = {'a'} if good else set()
        c.frustrations += not good
        x.watch(c, 1000 * i, lambda: {'heading_error': 0.1 if good else 0.8, 'velocity': 0.04, 'upright': 1.0})
        c.here = set()
        x.watch(c, 1000 * i + 500, lambda: {})
    assert (x.found, x.missed) == (12, 12), (x.found, x.missed)
    new = x.analyzer.get_new_insights()
    assert 'heading_error' in {n.factor for n in new}, new
    x.adapter.process_insights(new)
    x.adapt(c)
    assert c.zeal > 1.0, c.zeal


def test_the_tempo_of_the_planner_reaches_gait_and_path():
    from src.brain.action_centres import ActionCentres
    way = {}
    for pace in (1.0, 0.6):
        c = ActionCentres(0.002)
        c.pace = pace
        for _ in range(500):
            c.step([], 4.0, 0.0)
        way[pace] = c.x
    assert abs(way[0.6] / way[1.0] - 0.6) < 0.01, way
    move = {}
    for wire in ('distance', 'distance,tempo'):
        rc, out, _, body = train(*ARENA, '--centres', 'on', '--wire', wire, steps=1500)
        assert rc == 0, out[-1500:]
        move[wire] = body[-1]
    assert move['distance'] != move['distance,tempo']


def test_curiosity_pushes_the_drive_up_and_down():
    x = experience()
    for pe, sign in ((0.5, 1), (0.0, -1)):
        for _ in range(3000):
            x.explorer.update(pe, grid_coverage=0.5)
        assert sign * x.push() > 0.1, (pe, x.push())
    x.adapter.params['exploration_bias'] = 5.0
    assert x.push() <= x.PUSH


def test_a_tired_dog_wants_its_rest():
    from src.brain.cognitive_brain import CognitiveBrain
    from src.brain.drives import MotivationalDrives
    comfort = []
    for tired in (0.0, 1.0):
        fatigue = types.SimpleNamespace(level=tired)
        b = types.SimpleNamespace(push=None, autonomy=types.SimpleNamespace(
            wish={}, system=types.SimpleNamespace(drives=types.SimpleNamespace(drives={'fatigue': fatigue}))))
        d = MotivationalDrives()
        for _ in range(2000):
            d.compute_drive_strengths(CognitiveBrain._needs(b))
        comfort.append(d.state.comfort)
    assert comfort[1] > comfort[0] + 0.3, comfort


def test_asleep_nothing_hurts_and_it_goes_nowhere():
    from src.brain.action_centres import ActionCentres
    from src.brain.place_memory import PlaceMemory
    c = ActionCentres(0.002, memory=PlaceMemory())
    c.target, c.best = 'a', 0.5
    c.place['a'], c.kind['a'], c.novelty['a'] = (0.6, 0.0, 0.0), 'object', 0.3
    for _ in range(45000):                                 # 90 s, the usual night
        assert c.rest(0.0) == ('stay', 0.0)
    assert (c.x, c.y, c.pains, c.danger) == (0.0, 0.0, 0, {}) and c.t - c.nearer < 1.0 and c.novelty['a'] > 0.3
    # and the training loop does ask for it: a night in the whole animal
    from src.brain.action_centres import ActionCentres as A
    rc, out, _, _ = train(*ARENA, '--whole', '--yard', '--wake-minutes', '0.05', '--sleep-minutes', '0.4', '--seed', '3', steps=9000)
    assert rc == 0 and out.count(': asleep') >= 1, out[-1500:]
    night = [x for x in out.split('\n') if 'beh:' in x][-20:]
    assert all('beh:rest' in x for x in night), night
    from importlib import import_module
    text = open(os.path.join(ROOT, 'scripts', 'train_baby.py'), encoding='utf-8').read()
    assert import_module('src.brain.action_centres') and hasattr(A, 'rest') and '_centres.rest(' in text


def test_an_empty_place_is_noticed_on_ground_never_felt():
    from src.brain.action_centres import ActionCentres
    from src.brain.place_memory import PlaceMemory
    for d, noticed in ((4.0, True), (0.3, False)):         # nothing ahead, or something that may hide it
        c = ActionCentres(0.002, memory=PlaceMemory())
        m = c.memory
        c.place['a'], c.kind['a'], c.novelty['a'] = (0.7, 0.12, 0.0), 'object', 1.0
        for i in range(100):                               # 4 s of looking, a little past the place
            m.t = 0.04 * i
            m._see(m.cell(0.0, 0.0))
            m.meet(c, [], d)
        assert ('a' in m.gone) == noticed, (d, m.missing, m.gone)


def test_a_genome_changes_the_learning_rule():
    with tempfile.TemporaryDirectory() as tmp:
        good, bad = os.path.join(tmp, 'g.json'), os.path.join(tmp, 'b.json')
        json.dump({'pre_factor': 2.0, 'reward_factor': 2.0}, open(good, 'w'))
        json.dump({'nonsense': 1}, open(bad, 'w'))
        plain, new = train(steps=300), train('--plasticity-genome', good, steps=300)
        assert plain[0] == new[0] == 0, new[1][-1500:]
        assert plain[2][-1]['snn_weights_crc'] != new[2][-1]['snn_weights_crc']
        assert train('--plasticity-genome', bad, steps=50)[0] != 0


def test_switches_that_do_not_fit_are_refused():
    for extra, text in ((['--centres-memory'], '--centres-memory needs'), (['--yard-renew', '5'], '--yard-renew needs'),
                        (['--honest-body', '--creature-name', 'go2'], '--honest-body is for'),
                        (['--joint-feedback'], '--joint-feedback needs')):
        rc, out, _, _ = train(*extra, steps=50)
        assert rc != 0 and text in out, out[-500:]


if __name__ == '__main__':
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print('ok  ', name)
        except Exception as e:
            failed += 1
            print('FAIL', name, type(e).__name__, str(e)[:400])
    print(f'{len(tests) - failed} of {len(tests)} passed')
    sys.exit(1 if failed else 0)
