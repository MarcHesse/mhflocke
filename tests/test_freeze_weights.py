"""--freeze-weights holds every connection, and a change that slips through is an error (Logbook #376).

The runs are short real runs of train_baby in a temporary copy of creatures/bittle, so no
brain.pt, run folder or log of this repository is touched.

    py -3.11 tests/test_freeze_weights.py        (also works with pytest)
"""

__version__ = "1.2"
__logbook__ = 376
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts')]

from src.brain.cerebellar_learning import CerebellarConfig, CerebellarLearning
from src.brain.snn_controller import SNNConfig, SNNController

ARGS = ['--creature-name', 'bittle', '--neural-cpg', '--hardware-sensors', '--fresh', '--scene', 'flat',
        '--snn-substeps', '4', '--log-every', '50', '--steps', '620']


def raises(errors, fn, *args):
    try:
        fn(*args)
    except errors as e:
        return e
    raise AssertionError('no error raised')


def network(seed=1):
    """Small network with strong synapses (0.8-1.5, as snn_builder makes them) and live traces."""
    torch.manual_seed(seed)
    snn = SNNController(SNNConfig(n_neurons=60))
    snn.define_population('motor_hidden', torch.arange(0, 40))
    snn.define_population('output', torch.arange(40, 60))
    snn.connect_populations('motor_hidden', 'output', prob=0.5, weight_range=(0.8, 1.5))
    snn._eligibility = torch.ones(snn._n_synapses)
    return snn


def state(snn):
    return snn._weight_indices.clone(), snn._weight_values.clone()


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_learning_changes_weights():
    snn = network()
    before, crc = state(snn), snn.weights_checksum()
    snn.apply_rstdp(1.0)
    assert not same(before, state(snn)) and crc != snn.weights_checksum()


def test_frozen_weights_stay():
    snn = network()
    snn.freeze_weights()
    before = state(snn)
    for _ in range(20):
        snn.step(torch.rand(60) * 5)
        snn.apply_rstdp(1.0, 0.5)
    snn._astro_calcium[:] = 2.0                  # would grow synapses
    snn.synaptogenesis_step()
    assert same(before, state(snn))
    snn.verify_frozen_weights()


def test_freezing_applies_the_bounds_of_the_first_learning_step():
    """Else the control group keeps stronger connections than the learning group ever has."""
    learning, frozen = network(), network()
    assert float(learning._weight_values.abs().max()) > 1.0
    learning._eligibility.zero_()                # a learning step in which nothing is learned
    learning.apply_rstdp(1.0)
    frozen.freeze_weights()
    assert same(state(learning), state(frozen))


def test_unknown_writer_is_an_error():
    snn = network()
    snn.freeze_weights()

    def write():
        snn._weight_values = snn._weight_values * 1.01
    raises(RuntimeError, write)


def test_change_inside_the_tensor_is_found():
    snn = network()
    snn.freeze_weights()
    snn._weight_values[0] += 0.001
    raises(RuntimeError, snn.verify_frozen_weights)


def cerebellum(course):
    torch.manual_seed(1)
    snn = SNNController(SNNConfig(n_neurons=94))
    cb = CerebellarLearning(snn, n_actuators=8, config=CerebellarConfig(
        n_granule=40, n_golgi=10, n_purkinje=16, n_dcn=8, course_zone=course))
    edges = np.cumsum([0, 20, 40, 10, 16, 8])
    cb.set_populations(*[torch.arange(a, b) for a, b in zip(edges[:-1], edges[1:])])
    return cb


def exercise(cb, steps=220):
    """Tilt, joint errors and a ball to the side, so every learning rule gets a signal."""
    rng = np.random.default_rng(1)
    for i in range(steps):
        cb.snn.spikes = torch.rand(94) < 0.4
        cb.update(None, {
            'step': i, 'joint_positions': rng.normal(size=8), 'motor_commands': rng.normal(size=8),
            'orientation_euler': rng.normal(size=3) * 0.3, 'angular_velocity': rng.normal(size=3),
            'velocity': rng.normal(size=3), 'height': 0.08, 'standing_height': 0.09,
            'steering_offset': 0.3, 'ball_heading': float(rng.normal()), 'ball_distance': 2.0})


def test_cerebellum():
    for course in (False, True):
        learning, frozen = cerebellum(course), cerebellum(course)
        crc = learning.weights_checksum()
        pf, gain, heading = (learning._pf_pkc_weights.clone(), learning.inferior_olive._forward_gain.copy(),
                             learning.inferior_olive._heading_gain)
        exercise(learning)
        olive = learning.inferior_olive
        assert not torch.equal(pf, learning._pf_pkc_weights), 'the test does not reach PF-PkC'
        assert not np.array_equal(gain, olive._forward_gain), 'the test does not reach the forward model'
        assert heading != olive._heading_gain, 'the test does not reach the heading gain'
        assert learning.weights_checksum() != crc
        frozen.freeze_weights()
        pf = frozen._pf_pkc_weights.clone()
        exercise(frozen)
        frozen.verify_frozen_weights()
        assert torch.equal(pf, frozen._pf_pkc_weights)
        assert (frozen._course_w is not None) == course
        raises(RuntimeError, frozen.load_state_dict, frozen.state_dict())
        frozen.inferior_olive._forward_gain[0] += 0.01
        raises(RuntimeError, frozen.verify_frozen_weights)


def child(case, args):
    import train_baby
    from src.brain.cognitive_brain import CognitiveBrain
    from src.brain.creature_store import TrainingRecorder

    frames, write_stats = [], TrainingRecorder.record_training_stats

    def record(self, data):
        frames.append([data['weights_frozen'], data['snn_weights_crc'], data['cb_weights_crc'],
                       data['snn_weights_frozen'], data['cb_weights_frozen']])
        return write_stats(self, data)
    TrainingRecorder.record_training_stats = record

    if case in ('writer', 'hidden'):
        process, calls = CognitiveBrain.process, [0]

        def with_writer(self, *a, **k):
            calls[0] += 1
            if calls[0] == 120 and case == 'writer':
                self.snn._weight_values = self.snn._weight_values * 0.99
            if calls[0] == 120 and case == 'hidden':
                self.snn._weight_values[0] += 0.01
            return process(self, *a, **k)
        CognitiveBrain.process = with_writer
    sys.argv = ['train_baby.py'] + args
    train_baby.main()
    print('RESULT ' + json.dumps(frames))


def run(case, args):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(ROOT, 'creatures', 'bittle')
        dst = os.path.join(d, 'creatures', 'bittle')
        os.makedirs(dst)
        for name in os.listdir(src):
            p = os.path.join(src, name)
            if name in ('assets', 'meshes', 'meshes_obj'):
                shutil.copytree(p, os.path.join(dst, name))
            elif os.path.isfile(p) and name.endswith(('.xml', '.json')) and not name.startswith('_'):
                shutil.copy2(p, dst)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--child', case] + args, cwd=d,
                           env=dict(os.environ, PYTHONIOENCODING='utf-8'), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
    frames = [json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
    return r.returncode, r.stdout, (frames or [None])[0]


def test_run_learning():
    code, out, frames = run('plain', ARGS)
    assert code == 0, out[-400:]
    assert len(frames) > 5 and all(f[0] == 0 for f in frames)
    assert len({f[1] for f in frames}) > 5 and len({f[2] for f in frames}) > 5, 'nothing learned'
    assert 'Weights: learning' in out


def test_run_frozen():
    for extra in ([], ['--snn-io', 'hardware', '--no-competence-gate'], ['--cb-course', '--steering-mode', 'gait_blend']):
        code, out, frames = run('plain', ARGS + ['--freeze-weights'] + extra)
        assert code == 0, out[-400:]
        assert len(frames) > 5 and all(f == frames[0] and f[0] == f[3] == f[4] == 1 for f in frames), frames
        assert 'FROZEN, verified' in out


def test_run_holds_one_part():
    """--freeze-weights snn or cerebellum: that part stays, the other one learns (#462)."""
    for part, held, moving in (('snn', 1, 2), ('cerebellum', 2, 1)):
        code, out, frames = run('plain', ARGS + ['--freeze-weights', part])
        assert code == 0, out[-400:]
        assert all(f[0] == 0 and f[3:] == [int(part == 'snn'), int(part == 'cerebellum')] for f in frames), frames[:3]
        assert len({f[held] for f in frames}) == 1 and len({f[moving] for f in frames}) > 5, (part, frames[:3])
        assert f'{part} FROZEN, verified, the rest learning' in out


def test_run_same_start():
    """--same-start: learning and frozen runs begin with identical weights (#462)."""
    def start(*extra):
        code, out, _ = run('plain', ARGS + list(extra))
        assert code == 0, out[-400:]
        return out.split('checksum SNN ')[1].split(' ->')[0], out.split('cerebellum ')[-1][:8]
    scaling = ['--synaptic-scaling']
    for extra in ([], scaling, scaling + ['--symmetric-output-init'], scaling + ['--rstdp-w-max', '0.5']):
        learning = start('--same-start', *extra)
        for part in ('all', 'snn', 'cerebellum'):
            assert learning == start('--same-start', '--freeze-weights', part, *extra), (part, extra)
    assert start() != start('--freeze-weights'), 'without the switch they differ, which is why it exists'


def test_stability_gate_is_no_measure_of_learning():
    """It reaches 1.0 for anything that stays upright, so no display may call it the share of the network."""
    from train_baby import CompetenceGate
    gate = CompetenceGate()
    for i in range(6000):
        gate.update(i, 0.0, False, 1.0)
    assert gate.actor_competence == 1.0 and abs(gate.cpg_weight - gate.cpg_min) < 1e-9
    for name in ('src/viz/bittle_dashboard.py', 'scripts/render_insta_reel_bittle.py', 'src/viz/flog_dashboard.html'):
        with open(os.path.join(ROOT, name), encoding='utf-8') as f:
            text = f.read()
        for claim in ('1 - cpg', '1.0 - cpg', 'brain takes over', 'CPG / SNN MIX', 'SNN Actor vs CPG'):
            shown = [l for l in text.splitlines() if claim in l and 'widget showed' not in l]
            assert not shown, (name, claim, shown[:1])


def test_run_ends_on_unknown_writer():
    code, out, _ = run('writer', ARGS + ['--freeze-weights'])
    assert code != 0 and 'something tried to write them' in out, out[-400:]


def test_run_ends_on_hidden_change():
    code, out, _ = run('hidden', ARGS + ['--freeze-weights'])
    assert code != 0 and 'frozen SNN weights have changed' in out, out[-400:]


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_')]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
        except Exception as e:
            failed += 1
            print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed} of {len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(main())
