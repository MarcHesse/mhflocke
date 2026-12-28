"""An error must be visible, not turned into a plausible value (Logbook #394, #395).

Each fault_* test provokes the error on purpose; each normal_* test checks that the regular
path still gives the right value.

    py -3.11 tests/test_fail_visibly.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 395
import contextlib
import io
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.body.mujoco_creature import MuJoCoCreature
from src.brain.brain_persistence import load_brain
from src.brain.cerebellar_learning import CerebellarConfig, CerebellarLearning
from src.brain.empowerment import EmpowermentDrive
from src.brain.snn_controller import SNNConfig, SNNController
from src.bridge.instruction_parser import (COMPONENT_REGISTRY, FitnessBuilder, FitnessComponent,
                                           InstructionSpec)


def raises(errors, fn, *args):
    try:
        value = fn(*args)
    except errors as e:
        return e
    raise AssertionError(f'no error raised, returned {value!r}')


def creature(qpos):
    c = MuJoCoCreature.__new__(MuJoCoCreature)
    c.world = SimpleNamespace(_data=None if qpos is None else SimpleNamespace(qpos=np.array(qpos)))
    return c


def cerebellum(n_grc, n_pkc=8, n_dcn=8, n_mf=20, n_goc=10):
    snn = SNNController(SNNConfig(n_neurons=n_mf + n_grc + n_goc + n_pkc + n_dcn))
    cb = CerebellarLearning(snn, n_actuators=8, config=CerebellarConfig(
        n_granule=n_grc, n_golgi=n_goc, n_purkinje=n_pkc, n_dcn=n_dcn))
    edges = np.cumsum([0, n_mf, n_grc, n_goc, n_pkc, n_dcn])
    cb.set_populations(*[torch.arange(a, b) for a, b in zip(edges[:-1], edges[1:])])
    return cb


def flat(state, prefix=''):
    for k, v in state.items():
        if isinstance(v, dict):
            yield from flat(v, f'{prefix}{k}.')
        else:
            yield prefix + k, v.clone() if isinstance(v, torch.Tensor) else v


def same(a, b):
    a, b = dict(flat(a)), dict(flat(b))
    return a.keys() == b.keys() and all(
        torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k] for k in a)


def load_bundle(cb, cb_state):
    """load_brain() on a bundle that holds only a cerebellum; returns what it printed."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'brain.pt')
        torch.save({'cerebellum': cb_state}, path)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            load_brain(SimpleNamespace(), None, path, cerebellum=cb)
    return out.getvalue()


def test_fault_is_fallen():
    raises((AttributeError, TypeError), creature(None).is_fallen)


def test_normal_is_fallen():
    assert not creature([0, 0, 0.1, 1, 0, 0, 0]).is_fallen()
    assert creature([0, 0, 0.1, 0, 1, 0, 0]).is_fallen()        # on its back
    assert creature([0, 0, 0.01, 1, 0, 0, 0]).is_fallen()       # too low


def test_fault_empowerment():
    d = EmpowermentDrive()
    for i in range(30):
        d._action_history.append(float(i))                      # scalars instead of vectors
        d._state_history.append(np.array([float(i)]))
    raises(ValueError, d.compute_empowerment)


def test_normal_empowerment():
    d = EmpowermentDrive()
    for i in range(30):
        d.record(np.array([float(i), 0.0]), np.array([float(i), 1.0]))
    assert d.compute_empowerment() == d.last_empowerment > 0


def test_fault_fitness_component():
    fn = FitnessBuilder.from_spec(InstructionSpec(fitness_components=[FitnessComponent('distance')]))
    raises(AttributeError, fn, SimpleNamespace())


def test_fault_fitness_unknown_type():
    spec = InstructionSpec(fitness_components=[FitnessComponent('distance'), FitnessComponent('no_such_type')])
    e = raises(ValueError, FitnessBuilder.from_spec, spec)
    assert 'no_such_type' in str(e)


def test_normal_fitness():
    c = SimpleNamespace(get_distance_traveled=lambda: 2.0, _standing_steps=5, _step_count=10, _energy_spent=1.0,
                        get_position=lambda: np.zeros(3),
                        get_state=lambda: {'velocity': 1.0, 'height': 0.5})
    spec = InstructionSpec(fitness_components=[FitnessComponent('distance', 3.0), FitnessComponent('upright', 1.0)])
    assert FitnessBuilder.from_spec(spec)(c) == 6.5
    every = InstructionSpec(fitness_components=[FitnessComponent(t) for t in COMPONENT_REGISTRY])
    assert FitnessBuilder.from_spec(every)(c) > 0


def test_fault_cerebellum_wrong_granule_count():
    """The PF-PkC weights do not fit, the Purkinje layer does: was assigned without any check."""
    cb = cerebellum(40)
    before = dict(flat(cb.state_dict()))
    raises(ValueError, cb.load_state_dict, cerebellum(50).state_dict())
    assert same(before, cb.state_dict())


def test_fault_cerebellum_half_loaded():
    """Only the Purkinje layer does not fit: the weights were already replaced when it failed."""
    cb, other = cerebellum(40), cerebellum(40).state_dict()
    other['pf_pkc_weights'] = other['pf_pkc_weights'] + 1.0
    other['pkc_layer'] = cerebellum(40, n_pkc=6).state_dict()['pkc_layer']
    before = dict(flat(cb.state_dict()))
    raises(ValueError, cb.load_state_dict, other)
    assert same(before, cb.state_dict())


def test_fault_load_brain_reports():
    cb = cerebellum(40)
    before = dict(flat(cb.state_dict()))
    out = load_bundle(cb, cerebellum(40, n_pkc=6).state_dict())
    assert 'NOT loaded' in out and 'pf_pkc_weights' in out, out
    assert same(before, cb.state_dict())


def test_normal_load_brain():
    cb, other = cerebellum(40), cerebellum(40)
    other._pf_pkc_weights = other._pf_pkc_weights * 0.5
    other._pkc_layer.calcium += 0.25
    other._step = 7
    assert load_bundle(cb, other.state_dict()) == ''
    assert same(cb.state_dict(), other.state_dict())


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
    sys.exit(main())
