"""
Where does the left/right asymmetry of the output layer sit? (read-only)
=======================================================================
Logbook #318 follow-up. With --snn-motor-path add the robot drifts left from
about 17k steps on (50k run, 11.10.2026). The builder averages motor_hidden ->
output weights between bilateral leg pairs at init (#145), and nothing keeps
them symmetric during training. Input -> output and granule -> output are never
symmetrised. This script asks which of these carries the asymmetry after
training.

For every output neuron it sums the incoming (signed) weights per source
population. For each bilateral joint pair (Bittle actuator order: right =
0,1,4,5 = RF sh, RF kn, RR sh, RR kn; left = 2,3,6,7) it compares the right
neuron with its left mirror, separately for the push and the pull neuron.
The decoder turns push - pull into the joint command, so it also reports the
push-pull difference per joint and its right-left asymmetry.

Weights only. What a weight does depends on how often its source fires; the
probe (probe_output_drive.py) covers rates. A large weight asymmetry from a
source that fires at 1 % can matter less than a small one from the inputs.

Usage
-----
    py -3.11 scripts/analyze_output_symmetry.py --fresh
    py -3.11 scripts/analyze_output_symmetry.py creatures/bittle/v043_.../snn_state.pt
"""

__version__ = "0.1.0"
__logbook__ = 350

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.brain.snn_builder import build_snn_from_profile   # noqa: E402

SOURCES = ['input', 'granule_cells', 'motor_hidden', 'other']
SHORT = {'input': 'in', 'granule_cells': 'GrC', 'motor_hidden': 'MH', 'other': 'other'}
JOINTS = ['RF_sh', 'RF_kn', 'LF_sh', 'LF_kn', 'RR_sh', 'RR_kn', 'LR_sh', 'LR_kn']
PAIRS = [(0, 2), (1, 3), (4, 6), (5, 7)]   # (right, left)


def find_tensors(obj, path=''):
    out = []
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += find_tensors(v, f'{path}.{k}' if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += find_tensors(v, f'{path}[{i}]')
    return out


def load_weights(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    ts = find_tensors(state)
    idx = [t for t in ts if t[1].dim() == 2 and t[1].shape[0] == 2
           and t[1].dtype in (torch.int64, torch.int32)]
    if not idx:
        raise SystemExit(f'{path}: no [2, N] index tensor found')
    ipath, I = max(idx, key=lambda t: t[1].shape[1])
    n = I.shape[1]
    vals = [t for t in ts if t[1].dim() == 1 and t[1].shape[0] == n and t[1].is_floating_point()]
    pref = [t for t in vals if 'weight' in t[0].lower() and 'elig' not in t[0].lower()]
    cand = pref or vals
    if not cand:
        raise SystemExit(f'{path}: no float tensor of length {n} next to {ipath}')
    vpath, V = cand[0]
    return I.long(), V.float(), f'indices "{ipath}", values "{vpath}"'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('state', nargs='?', default=None)
    ap.add_argument('--fresh', action='store_true')
    args = ap.parse_args()

    with open(os.path.join(REPO, 'creatures', 'bittle', 'profile.json'), 'r', encoding='utf-8') as f:
        profile = json.load(f)
    torch.manual_seed(42)
    built = build_snn_from_profile(profile, n_actuators=8, device='cpu', verbose=False)
    pops = built.pops
    n = built.snn.config.n_neurons
    out_ids = pops['output'].tolist()
    npm = len(out_ids) // 8

    src_of = np.full(n, SOURCES.index('other'))
    for name in ('input', 'granule_cells', 'motor_hidden'):
        src_of[pops[name].numpy()] = SOURCES.index(name)

    if args.fresh or args.state is None:
        I = built.snn._weight_indices.cpu().long()
        V = built.snn._weight_values.cpu().float()
        label = 'fresh network (builder, seed 42)'
    else:
        I, V, where = load_weights(args.state)
        label = f'{args.state}  ({where})'

    # W_in[out_neuron_local, source] = summed signed weight
    W_in = np.zeros((len(out_ids), len(SOURCES)))
    pos = {nid: k for k, nid in enumerate(out_ids)}
    pre = I[0].numpy()
    post = I[1].numpy()
    vals = V.numpy()
    for s, t, w in zip(pre, post, vals):
        k = pos.get(int(t))
        if k is not None:
            W_in[k, src_of[int(s)]] += float(w)

    print(label)
    print(f'{npm} output neurons per joint (push = first, pull = second); signed weight sums')
    print()
    print('PER JOINT  (push - pull, by source)')
    hdr = f'{"joint":7s} ' + ''.join(f'{SHORT[s]:>8s}' for s in SOURCES) + f'{"total":>8s}'
    print(hdr)
    net = np.zeros((8, len(SOURCES)))
    for j in range(8):
        push = W_in[j * npm]
        pull = W_in[j * npm + 1] if npm > 1 else np.zeros(len(SOURCES))
        net[j] = push - pull
        print(f'{JOINTS[j]:7s} ' + ''.join(f'{v:8.2f}' for v in net[j]) + f'{net[j].sum():8.2f}')

    print()
    print('RIGHT - LEFT  (mirror pairs; 0 = symmetric)')
    print(f'{"pair":15s} ' + ''.join(f'{SHORT[s]:>8s}' for s in SOURCES) + f'{"total":>8s}')
    tot_abs = np.zeros(len(SOURCES))
    for r, l in PAIRS:
        d = net[r] - net[l]
        tot_abs += np.abs(d)
        print(f'{JOINTS[r]}-{JOINTS[l]:7s} ' + ''.join(f'{v:8.2f}' for v in d) + f'{d.sum():8.2f}')
    print(f'{"sum |R-L|":15s} ' + ''.join(f'{v:8.2f}' for v in tot_abs) + f'{tot_abs.sum():8.2f}')

    print()
    print('PUSH and PULL neurons separately, sum |R-L| by source')
    for role, off in (('push', 0), ('pull', 1)):
        if off >= npm:
            continue
        acc = np.zeros(len(SOURCES))
        for r, l in PAIRS:
            acc += np.abs(W_in[r * npm + off] - W_in[l * npm + off])
        print(f'   {role}: ' + '  '.join(f'{SHORT[s]} {v:.2f}' for s, v in zip(SOURCES, acc)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
