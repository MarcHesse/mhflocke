"""
Do the granule cells carry the gait phase? (read-only, no body)
==============================================================
11.10.2026, logbook #325. With the climbing-fibre kicks removed
(--cb-output pf) the cerebellum's learned output is a near-constant ~0.001 rad:
nothing phase-specific was learned. A cerebellum can only learn corrections
timed to the gait if its granule cells represent the gait phase. This script
checks whether they do.

What it does
------------
1. Builds the Bittle SNN with build_snn_from_profile (same as the simulator).
2. Drives it like a walking robot, without physics: joint targets from
   OpenCatController (trot, absolute MJCF radians, as commanded in training),
   CPG phase sin/cos, level IMU. The gait period is measured first from the
   controller's own joint targets, so phase input and decoding target match the
   actual gait.
3. Encodes the input in one of the codes in use:
     gauss     rate_encode, 1 neuron per channel (simulator, --hardware-sensors)
     hardware  snn_io.encode_hardware_bittle (bridge, raw)
     unsigned  snn_io.encode_unsigned_bittle (--snn-io-encoding unsigned)
     onoff     snn_io.encode_onoff_bittle (0.1.2; rest = silence, both signs)
4. Records spike counts per control step for input (mossy fibres), granule
   cells and motor_hidden, smoothed with an EMA (--smooth control steps).
5. Linear decoding (ridge regression, contiguous 5-fold cross-validation) of
   sin and cos of the gait phase from each population. R^2 = how much of the
   phase can be read back. Null: the same decoder on harmonics of periods
   unrelated to the gait (0.61, 0.79, 1.31, 1.53 x period) = chance floor.

No plasticity is run (R-STDP off); synaptogenesis runs as in the SNN config
unless --no-synaptogenesis is given (0.1.1). Synaptogenesis rewires granule
cells every synaptogenesis_interval SNN steps (#319); contiguous cross-
validation then trains and tests on different wirings.

Usage
-----
    py -3.11 scripts/probe_granule_phase.py --encoding hardware
    py -3.11 scripts/probe_granule_phase.py --encoding gauss --substeps 10
    py -3.11 scripts/probe_granule_phase.py --encoding unsigned --gain 2
"""

__version__ = "0.1.2"
__logbook__ = 355
__status__ = "neu"

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.brain.snn_builder import build_snn_from_profile                 # noqa: E402
from src.body.mujoco_creature import rate_encode                          # noqa: E402
from src.body.opencat_controller import OpenCatController                 # noqa: E402
from src.brain.snn_io import (encode_hardware_bittle, encode_unsigned_bittle,  # noqa: E402
                              encode_onoff_bittle)

DT = 0.002


def measure_period(n_probe=3000):
    """Gait period in control steps from the controller's joint targets."""
    c = OpenCatController()
    c.set_gait('trot')
    xs = np.array([np.array(c.step(DT), dtype=np.float64) for _ in range(n_probe)])
    x = xs[:, 1] - xs[:, 1].mean()          # RF knee
    if np.allclose(x, 0):
        x = xs[:, 0] - xs[:, 0].mean()
    ac = np.correlate(x, x, mode='full')[len(x) - 1:]
    ac /= max(1e-12, ac[0])
    # first peak after the first zero crossing
    zc = np.where(ac < 0)[0]
    start = int(zc[0]) if len(zc) else 10
    lag = start + int(np.argmax(ac[start:n_probe // 2]))
    return lag, float(ac[lag])


def encode(snn, mode, joints, cpg_s, cpg_c, gain):
    if mode == 'hardware':
        return encode_hardware_bittle(snn, joints, cpg_s, cpg_c, 0.0, 0.0, 0.0)
    if mode == 'unsigned':
        return encode_unsigned_bittle(snn, joints, cpg_s, cpg_c, 0.0, 0.0, 0.0, gain=gain)
    if mode == 'onoff':
        return encode_onoff_bittle(snn, joints, cpg_s, cpg_c, 0.0, 0.0, 0.0, gain=gain)
    # gauss: encode_sensory_bittle layout + rate_encode with 1 neuron per channel
    s = np.zeros(19, dtype=np.float32)
    for i in range(8):
        s[i] = np.clip(joints[i] / np.pi + 0.5, 0.0, 1.0)
    s[8], s[9] = cpg_s, cpg_c
    s[10], s[11], s[12], s[13] = 0.5, 0.5, 0.5, 1.0
    n = snn.config.n_neurons
    x = torch.zeros(n)
    thr = snn.config.v_threshold
    for c, v in enumerate(s):
        x[c] = rate_encode(float(v), 1, min_val=0.0, max_val=1.0, gain=thr * 2.0)[0]
    tonic = getattr(snn, '_hidden_tonic_current', 0.02)
    if tonic > 0 and 'hidden' in snn.populations:
        x[snn.populations['hidden']] += tonic
    return x


def ridge_cv_r2(X, y, lam, folds=5):
    """Mean R^2 over contiguous folds; X standardised on the training part."""
    n = len(y)
    edges = np.linspace(0, n, folds + 1).astype(int)
    pred = np.zeros(n)
    for k in range(folds):
        te = np.zeros(n, dtype=bool)
        te[edges[k]:edges[k + 1]] = True
        tr = ~te
        mu = X[tr].mean(0)
        sd = X[tr].std(0)
        sd[sd < 1e-9] = 1.0
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        ym = y[tr].mean()
        A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (y[tr] - ym))
        pred[te] = Xte @ w + ym
    ss = ((y - y.mean()) ** 2).sum()
    return max(0.0, 1.0 - ((y - pred) ** 2).sum() / max(1e-12, ss))


def decode(X, phase, lam):
    r_s = ridge_cv_r2(X, np.sin(phase), lam)
    r_c = ridge_cv_r2(X, np.cos(phase), lam)
    return 0.5 * (r_s + r_c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoding', choices=['gauss', 'hardware', 'unsigned', 'onoff'], default='hardware')
    ap.add_argument('--gain', type=float, default=1.0, help='unsigned and onoff')
    ap.add_argument('--substeps', type=int, default=6)
    ap.add_argument('--steps', type=int, default=6000, help='control steps')
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--smooth', type=float, default=5.0, help='EMA in control steps')
    ap.add_argument('--lam', type=float, default=10.0, help='ridge penalty')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-synaptogenesis', action='store_true',
                    help='set SNNConfig.synaptogenesis_interval = 0 for this probe')
    ap.add_argument('--json', type=str, default=None)
    args = ap.parse_args()

    period, ac = measure_period()
    print(f'gait period from controller joint targets: {period} control steps '
          f'({period * DT:.3f} s), autocorrelation {ac:.2f}')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with open(os.path.join(REPO, 'creatures', 'bittle', 'profile.json'), 'r', encoding='utf-8') as f:
        profile = json.load(f)
    built = build_snn_from_profile(profile, n_actuators=8, device='cpu', verbose=False)
    snn = built.snn
    if args.no_synaptogenesis:
        snn.config.synaptogenesis_interval = 0
    pops = {k: built.pops[k].cpu() for k in ('input', 'granule_cells', 'motor_hidden')}

    ctl = OpenCatController()
    ctl.set_gait('trot')
    a = 1.0 / max(1.0, args.smooth)
    ema = {k: np.zeros(len(v)) for k, v in pops.items()}
    rec = {k: [] for k in pops}
    phases = []
    for t in range(args.steps):
        joints = np.array(ctl.step(DT), dtype=np.float64)
        ph = 2 * math.pi * t / period
        x = encode(snn, args.encoding, joints, math.sin(ph), math.cos(ph), args.gain)
        counts = torch.zeros(snn.config.n_neurons)
        for _ in range(args.substeps):
            counts += snn.step(x).float().cpu()
        for k, ids in pops.items():
            ema[k] += a * (counts[ids].numpy() - ema[k])
            if t >= args.warmup:
                rec[k].append(ema[k].copy())
        if t >= args.warmup:
            phases.append(ph)

    phase = np.array(phases)
    print(f'encoding {args.encoding}' + (f' gain {args.gain:g}' if args.encoding in ('unsigned', 'onoff') else '')
          + f', substeps {args.substeps}'
          + (', synaptogenesis OFF' if args.no_synaptogenesis else '')
          + f', {len(phase)} control steps after warmup '
          f'({len(phase) / period:.1f} gait cycles), EMA {args.smooth:g} steps')
    print()
    print(f'{"population":14s} {"n":>4s} {"active":>7s} {"rate":>8s} | {"R2 phase":>9s} '
          f'{"null mean":>10s} {"null max":>9s}')
    out = {}
    for k, ids in pops.items():
        X = np.array(rec[k])
        rate = X.mean() / args.substeps
        active = float((X.sum(0) > 0).mean())
        r2 = decode(X, phase, args.lam)
        nulls = [decode(X, phase / f, args.lam) for f in (0.61, 0.79, 1.31, 1.53)]
        out[k] = {'r2': r2, 'null_mean': float(np.mean(nulls)), 'null_max': float(np.max(nulls)),
                  'active': active, 'rate': float(rate)}
        print(f'{k:14s} {len(ids):4d} {active:7.2f} {rate:8.4f} | {r2:9.3f} '
              f'{np.mean(nulls):10.3f} {np.max(nulls):9.3f}')
    print()
    print('active = share of neurons that fired at least once; rate = spikes per neuron per substep.')
    print('R2 phase clearly above null max = the population carries the gait phase.')
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump({'version': __version__, 'args': vars(args), 'period': period, 'results': out}, f, indent=2)
        print(f'JSON -> {args.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
