"""
MH-FLOCKE -- symmetric inputs to the output layer at initialisation
===================================================================
11.10.2026, logbook #318.

Measured (scripts/analyze_output_symmetry.py, Bittle, fresh network): the
summed input weights of mirrored output neurons differ already at birth,
right minus left over the four bilateral joint pairs:

    input -> output          15.3
    granule_cells -> output   9.4
    motor_hidden -> output    6.3   (despite the #145 averaging, which equalises
                                     the MEAN weight, not the SUM -- mirrored
                                     neurons have different synapse counts)

input and granule_cells are protected populations: R-STDP never changes these
projections, so their birth asymmetry stays for the whole run. With
--synaptic-scaling (motor_hidden -> output symmetric), a 50k run with the
motor path connected still drifted, and the R-STDP output pulled to one side in
84 % of the logged frames. The remaining weight asymmetry sits only in these
two protected projections.

symmetrize_output_inputs() equalises, for every bilateral joint pair and every
output neuron role (push, pull), the SUM of excitatory and the SUM of
inhibitory weights per source population between the right neuron and its
left mirror. The individual weights and the connection pattern are kept; only
the totals become equal.

0.1.1 (11.10.2026): the stronger side is scaled DOWN to the weaker one. 0.1.0
scaled both to the pair mean and left a residual of a third (input 30.1 ->
10.6, granule 26.5 -> 6.2): input -> output has ~5 synapses per neuron, most
weights sit at the 1.0 bound after clamping, so the side with fewer synapses
could not be scaled up, and pairs where one side had no synapse of a sign were
skipped. Scaling down never crosses a bound, so the totals become exactly
equal; if one side has none, the other is set to zero. Cost: total drive into
the output layer drops, because the stronger side always gives way.

Weights are first clamped to the bounds R-STDP enforces on every call
(excitatory [0, 1], inhibitory [-1, 0]) -- otherwise the first R-STDP step
would clamp the 0.8-1.5 input weights and undo the equalisation. Scaling up can
push single weights past a bound again, so equalise + clamp is repeated; the
residual is reported.

Synaptogenesis can later prune or add synapses in these projections; that is
not prevented here.
"""

__version__ = "0.1.1"     # module version (MAJOR.MINOR.PATCH)
__logbook__ = 320
__status__  = "neu"

from typing import Dict, Iterable, List, Sequence, Tuple

import torch

# Bittle actuator order: 0 RF_sh, 1 RF_kn, 2 LF_sh, 3 LF_kn,
#                        4 RR_sh, 5 RR_kn, 6 LR_sh, 7 LR_kn
BITTLE_PAIRS: List[Tuple[int, int]] = [(0, 2), (1, 3), (4, 6), (5, 7)]   # (right, left)


def _clamp_by_type(snn, w: torch.Tensor) -> torch.Tensor:
    exc = snn.neuron_types[snn._weight_indices[0]] > 0
    return torch.where(exc, w.clamp(min=0.0, max=1.0), w.clamp(min=-1.0, max=0.0))


def _pair_residual(snn, w, out_ids, pairs, n_per_joint, is_src) -> float:
    pre, post = snn._weight_indices[0], snn._weight_indices[1]
    total = 0.0
    for r, l in pairs:
        for k in range(n_per_joint):
            nr = int(out_ids[r * n_per_joint + k])
            nl = int(out_ids[l * n_per_joint + k])
            for sgn in (1.0, -1.0):
                mr = is_src[pre] & (post == nr) & (w * sgn > 0)
                ml = is_src[pre] & (post == nl) & (w * sgn > 0)
                total += abs(float(w[mr].abs().sum()) - float(w[ml].abs().sum()))
    return total


def symmetrize_output_inputs(snn,
                             n_per_joint: int,
                             pairs: Sequence[Tuple[int, int]] = BITTLE_PAIRS,
                             sources: Iterable[str] = ('input', 'granule_cells'),
                             target: str = 'output',
                             iterations: int = 3) -> Dict[str, Tuple[float, float]]:
    """Equalise summed input weights of mirrored output neurons, per source.

    Returns {source: (residual_before, residual_after)}, where residual is the
    sum over pairs, roles and signs of |sum_right - sum_left|.
    """
    if target not in snn.populations or snn._weight_indices is None or snn._n_synapses == 0:
        return {}
    out_ids = snn.populations[target]
    n = snn.config.n_neurons
    pre, post = snn._weight_indices[0], snn._weight_indices[1]

    w = _clamp_by_type(snn, snn._weight_values.clone())
    report: Dict[str, Tuple[float, float]] = {}

    for src in sources:
        if src not in snn.populations:
            continue
        is_src = torch.zeros(n, dtype=torch.bool, device=w.device)
        is_src[snn.populations[src]] = True
        before = _pair_residual(snn, _clamp_by_type(snn, snn._weight_values), out_ids,
                                pairs, n_per_joint, is_src)
        for _ in range(max(1, iterations)):
            for r, l in pairs:
                for k in range(n_per_joint):
                    nr = int(out_ids[r * n_per_joint + k])
                    nl = int(out_ids[l * n_per_joint + k])
                    for sgn in (1.0, -1.0):
                        mr = is_src[pre] & (post == nr) & (w * sgn > 0)
                        ml = is_src[pre] & (post == nl) & (w * sgn > 0)
                        sr = float(w[mr].abs().sum())
                        sl = float(w[ml].abs().sum())
                        if sr <= 0.0 and sl <= 0.0:
                            continue
                        m = min(sr, sl)          # weaker side; 0 if one side has none
                        if sr > 0.0:
                            w[mr] = w[mr] * (m / sr)
                        if sl > 0.0:
                            w[ml] = w[ml] * (m / sl)
            w = _clamp_by_type(snn, w)
        after = _pair_residual(snn, w, out_ids, pairs, n_per_joint, is_src)
        report[src] = (before, after)

    snn._weight_values = w
    snn._dense_weights_dirty = True
    snn._rebuild_sparse_weights()
    return report
