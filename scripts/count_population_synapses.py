"""
Count synapses between populations in a saved SNN state (read-only).
====================================================================
Logbook #318 follow-up. In the builder no synapse leaves the output layer:
output neurons only receive (from input, granule cells, motor_hidden). The
question is whether synaptogenesis grows synapses FROM output neurons into
other populations during training. If it does, output spikes have a real
signal path into the rest of the network (e.g. granule cells -> cerebellum).

Population ID ranges are recomputed with the same builder that made the
network (build_snn_from_profile, verbose off), so they match the run.

Usage
-----
    py -3.11 scripts/count_population_synapses.py creatures/bittle/v043_.../snn_state.pt
    py -3.11 scripts/count_population_synapses.py --fresh
        (--fresh: the freshly built network, as reference)
"""

__version__ = "0.1.0"
__logbook__ = 352

import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.brain.snn_builder import build_snn_from_profile   # noqa: E402

ORDER = ['input', 'output', 'granule_cells', 'golgi_cells',
         'purkinje_cells', 'dcn', 'motor_hidden']
SHORT = {'input': 'in', 'output': 'out', 'granule_cells': 'GrC', 'golgi_cells': 'GoC',
         'purkinje_cells': 'PkC', 'dcn': 'DCN', 'motor_hidden': 'MH'}


def find_indices(obj, path=''):
    """Search a loaded state for a [2, N] long tensor of synapse indices."""
    hits = []
    if isinstance(obj, torch.Tensor):
        if obj.dim() == 2 and obj.shape[0] == 2 and obj.dtype in (torch.int64, torch.int32):
            hits.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits += find_indices(v, f'{path}.{k}' if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits += find_indices(v, f'{path}[{i}]')
    return hits


def describe(obj, depth=0, max_depth=2):
    pad = '  ' * depth
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                print(f'{pad}{k}: tensor {tuple(v.shape)} {v.dtype}')
            elif isinstance(v, dict) and depth < max_depth:
                print(f'{pad}{k}: dict')
                describe(v, depth + 1, max_depth)
            else:
                print(f'{pad}{k}: {type(v).__name__}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('state', nargs='?', default=None)
    ap.add_argument('--fresh', action='store_true')
    args = ap.parse_args()

    with open(os.path.join(REPO, 'creatures', 'bittle', 'profile.json'), 'r', encoding='utf-8') as f:
        profile = json.load(f)
    torch.manual_seed(42)
    built = build_snn_from_profile(profile, n_actuators=8, device='cpu', verbose=False)
    pops = {k: v for k, v in built.pops.items() if k in ORDER}
    n = built.snn.config.n_neurons
    owner = torch.full((n,), -1, dtype=torch.long)
    for i, name in enumerate(ORDER):
        owner[pops[name]] = i

    if args.fresh or args.state is None:
        idx = built.snn._weight_indices.cpu()
        label = 'fresh network (builder, seed 42)'
    else:
        state = torch.load(args.state, map_location='cpu', weights_only=False)
        hits = find_indices(state)
        if not hits:
            print(f'{args.state}: no [2, N] index tensor found. Contents:')
            describe(state if isinstance(state, dict) else {'state': state})
            return 1
        path, idx = max(hits, key=lambda h: h[1].shape[1])
        idx = idx.long()
        label = f'{args.state}  (indices at "{path}", {idx.shape[1]} synapses)'
        if int(idx.max()) >= n:
            print(f'index {int(idx.max())} >= n_neurons {n}: state does not match this profile')
            return 1

    src_p = owner[idx[0]]
    tgt_p = owner[idx[1]]
    k = len(ORDER)
    M = torch.zeros(k, k, dtype=torch.long)
    for s in range(k):
        for t in range(k):
            M[s, t] = int(((src_p == s) & (tgt_p == t)).sum())

    print(label)
    print('rows = source, columns = target')
    head = 'from\\to ' + ''.join(f'{SHORT[p]:>7s}' for p in ORDER)
    print(head)
    for s, name in enumerate(ORDER):
        print(f'{SHORT[name]:7s} ' + ''.join(f'{int(M[s, t]):7d}' for t in range(k)))
    out_row = int(M[ORDER.index('output')].sum())
    print()
    print(f'synapses LEAVING the output layer: {out_row}')
    if out_row:
        for t, name in enumerate(ORDER):
            c = int(M[ORDER.index('output'), t])
            if c:
                print(f'   output -> {name}: {c}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
