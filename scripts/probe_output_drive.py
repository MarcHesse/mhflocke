"""
Probe: what drives the output layer of the Bittle SNN?
======================================================
Read-only diagnostic for logbook #312 ("the output layer fires at ~2 % of its
capacity"). Changes nothing in the training code.

What it does
------------
1. Builds the Bittle SNN with build_snn_from_profile() -- the same builder the
   simulator uses (#159), same profile, same seed, so the topology and initial
   weights match a --fresh training run.
2. Encodes a sensor vector with the SAME functions the simulator uses in
   --hardware-sensors mode (encode_sensory_bittle + rate_encode, copied loop
   from MuJoCoCreature._get_sensor_input_hardware): stand-pose joint angles,
   level IMU, no obstacle, CPG phase advancing with a fixed period.
3. Steps the SNN for N control steps x S substeps WITHOUT plasticity and
   records, for every output neuron and every substep, what arrives:
     - incoming excitatory / inhibitory spikes, split by source population
     - synaptic current per source (x10, i.e. the value that enters the
       Izhikevich equation)
     - membrane potential and spikes
4. Reports per-population firing rates, the output drive budget, and what the
   motor decoder would make of the output spikes.

Limits (read before trusting the numbers)
-----------------------------------------
- No body, no CognitiveBrain, no R-STDP. This is the substrate at --fresh
  initialisation, driven by a stand-pose input. A training run changes the
  weights and the neuromodulator levels over time.
- Sensor values are synthetic (stand pose, level body). Joint angles are taken
  from STAND_CTRL in actuator order; the simulator reads qpos order. For the
  encoding this only permutes channels.
- Synaptogenesis runs as in training (interval from SNNConfig); the probe
  re-reads the weights whenever they are rebuilt.

Bias sweep (0.2.0)
------------------
--bias POP=VALUE adds a constant current to a population on every substep
(in the same units as the sensor input, i.e. x10 inside Izhikevich). It can be
given several times. --sweep POP runs the probe once per value in --sweep-values
and prints a compact table, to see how much extra drive a population needs and
how the rest of the network responds. POP is a population name known to the
SNN (output, motor_hidden, granule_cells, hidden, ...). Nothing is changed in
the training code; this answers how large an intrinsic-excitability term would
have to be before one is built.

Decoder variants (0.3.0)
------------------------
The sweep showed that the output layer cannot be driven much faster: an RS
Izhikevich neuron with d=8 stays near 20-30 Hz even with strong extra current.
decode_motor_spikes() divides by substeps*half, so ctrl=1.0 needs one spike per
substep (1000 Hz). Section 5 re-reads the SAME recorded spike counts in two
alternative ways, offline, without touching the simulator:
  ref   (push - pull) / (substeps * half * r_ref), clipped to +-1
  ema   exponential moving average of push and pull counts over --ema-tau
        control steps, then divided like 'ref'
For each it reports |ctrl| (scale) and the mean step-to-step change (jitter).
With a constant stand-pose input there is no 'right' ctrl; the point is the
range and the smoothness the readout can reach.

Information test (0.4.0)
------------------------
The CPG phase is the only input that changes over time in this setup. Section 6
regresses each decoder variant, per joint, on [sin, cos, sin2, cos2] of the
phase (first and second harmonic) and reports R^2: the share of the output's
variation that follows the input. The second harmonic is included because
rate_encode() centres its single Gaussian on 0, so +sin and -sin produce the
same current and only |sin| reaches the network.
Null test (0.4.1): a smoothed signal has few independent samples, so R^2 on
pure noise is not zero. The same regression is run against harmonics of
periods unrelated to the CPG (0.61, 0.79, 1.31, 1.53 x period); their mean and
maximum R^2 are the chance floor. Only R^2 clearly above that floor counts.
--linear-encoding replaces rate_encode() in the probe (not in the simulator) by
a monotonic code that keeps the sign: current = 2 * u, with u = (v + 1) / 2 for
the two CPG channels and u = v for all others (values already in [0, 1]).

Usage
-----
    py -3.11 scripts/probe_output_drive.py
    py -3.11 scripts/probe_output_drive.py --r-ref 0.03 --ema-tau 20
    py -3.11 scripts/probe_output_drive.py --ema-tau 30 --linear-encoding
    py -3.11 scripts/probe_output_drive.py --steps 2000 --substeps 10 --json out.json
    py -3.11 scripts/probe_output_drive.py --bias output=0.3
    py -3.11 scripts/probe_output_drive.py --sweep output
    py -3.11 scripts/probe_output_drive.py --sweep hidden
"""

__version__ = "0.4.1"
__logbook__ = 357

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.brain.snn_builder import build_snn_from_profile          # noqa: E402
from src.body.mujoco_creature import encode_sensory_bittle, rate_encode  # noqa: E402
from src.body.opencat_controller import STAND_CTRL                 # noqa: E402

I_SCALE = 10.0   # snn_controller.step(): I = (I_syn + external) * 10 for Izhikevich

CHANNEL_NAMES = ([f'joint{i}' for i in range(8)]
                 + ['cpg_sin', 'cpg_cos', 'pitch', 'roll', 'yaw', 'upright', 'ultrasonic']
                 + [f'pad{i}' for i in range(4)])
IMU_LEVEL = {'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0, 'upright': 1.0}


CPG_CHANNELS = (8, 9)   # cpg_sin, cpg_cos in encode_sensory_bittle()


def build_input(snn, sensory, linear=False):
    """Copy of MuJoCoCreature._get_sensor_input_hardware() population coding.

    linear=True: probe-only monotonic code that keeps the sign (see docstring).
    """
    n = snn.config.n_neurons
    x = torch.zeros(n, device=snn.device, dtype=snn.dtype)
    thr = snn.config.v_threshold
    n_input = len(snn.populations.get('input', []))
    npc = max(1, n_input // len(sensory)) if n_input > 0 else 1
    idx = 0
    for c, val in enumerate(sensory):
        if linear:
            u = (float(val) + 1.0) / 2.0 if c in CPG_CHANNELS else float(val)
            enc = torch.full((npc,), thr * 2.0 * min(1.0, max(0.0, u)))
        else:
            enc = rate_encode(float(val), npc, min_val=0.0, max_val=1.0, gain=thr * 2.0)
        end = min(idx + npc, n_input, n)
        if end - idx > 0:
            x[idx:end] = enc[:end - idx]
        idx = end
        if idx >= n:
            break
    tonic = getattr(snn, '_hidden_tonic_current', 0.02)
    if tonic > 0 and 'hidden' in snn.populations:
        x[snn.populations['hidden']] += tonic
    return x, npc


def dense_weights(snn):
    n = snn.config.n_neurons
    W = torch.zeros(n, n, dtype=torch.float32)
    if snn._weight_indices is not None and snn._n_synapses > 0:
        W[snn._weight_indices[0].cpu(), snn._weight_indices[1].cpu()] = \
            snn._weight_values.cpu().float()
    return W


def parse_bias(items):
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit(f'--bias expects POP=VALUE, got {it!r}')
        k, v = it.split('=', 1)
        out[k.strip()] = float(v)
    return out


def run(args, biases, verbose=True):
    """One probe run. Returns a summary dict."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with open(os.path.join(REPO, 'creatures', 'bittle', 'profile.json'), 'r', encoding='utf-8') as f:
        profile = json.load(f)
    n_act = 8
    built = build_snn_from_profile(profile, n_actuators=n_act, device='cpu', verbose=verbose)
    snn = built.snn
    pops = built.pops

    for pop in biases:
        if pop not in snn.populations:
            raise SystemExit(f'unknown population {pop!r}; known: {sorted(snn.populations)}')

    out_ids = pops['output'].cpu()
    n_out = len(out_ids)
    npm = max(1, n_out // n_act)
    half = max(1, npm // 2)

    sources = {
        'input': pops['input'].cpu(),
        'granule': pops['granule_cells'].cpu(),
        'motor_hidden': pops['motor_hidden'].cpu(),
    }
    known = torch.cat(list(sources.values()))
    other_mask = torch.ones(snn.config.n_neurons, dtype=torch.bool)
    other_mask[known] = False
    sources['other'] = torch.nonzero(other_mask).squeeze(1)

    bias_vec = torch.zeros(snn.config.n_neurons, device=snn.device, dtype=snn.dtype)
    for pop, val in biases.items():
        bias_vec[snn.populations[pop]] += val

    # ---- 1. Encoding of the synthetic sensor vector ----
    sens0 = encode_sensory_bittle(np.array(STAND_CTRL), np.array([0.0, 1.0]), IMU_LEVEL, -1.0)
    x0, npc = build_input(snn, sens0, linear=args.linear_encoding)
    if verbose:
        print()
        enc_name = 'LINEAR (probe only)' if args.linear_encoding else 'rate_encode, as in the simulator'
        print(f'1. INPUT ENCODING  {enc_name}; {npc} neuron(s) per channel, current x{I_SCALE:.0f}'
              f' = value entering Izhikevich')
        in_ids = pops['input'].cpu()
        for c, (nm, v) in enumerate(zip(CHANNEL_NAMES, sens0)):
            cur = float(x0[in_ids[c * npc:(c + 1) * npc]].mean()) * I_SCALE
            print(f'   {nm:11s} value {v:6.3f}  ->  current {cur:6.2f}')
        if biases:
            print('   extra bias: ' + ', '.join(f'{k}={v} (x10 = {v * I_SCALE:.1f})' for k, v in biases.items()))

    # ---- 2. Run ----
    W = dense_weights(snn)
    w_ref = snn._weight_values
    W_out = W[:, out_ids]
    pop_spikes = {k: 0.0 for k in pops if k != 'mossy_fibers'}
    pop_sizes = {k: max(1, len(v)) for k, v in pops.items()}

    rec = {k: [] for k in ('exc_in', 'inh_in', 'I_net', 'V_mean', 'V_max', 'out_spk')}
    src_I = {k: [] for k in sources}
    src_n_exc = {k: [] for k in sources}
    ctrl_abs = []
    per_neuron_spk = torch.zeros(n_out)
    n_sub_stats = 0
    n_joints = n_out // npm
    r_ref = args.r_ref
    alpha = 1.0 / max(1.0, args.ema_tau)
    ema_push = np.zeros(n_joints)
    ema_pull = np.zeros(n_joints)
    dec = {k: {'abs': [], 'jit': [], 'prev': None, 'series': []} for k in ('current', 'ref', 'ema')}
    phase_series = []

    for t in range(args.steps):
        ph = 2 * math.pi * t / args.period
        sens = encode_sensory_bittle(np.array(STAND_CTRL), np.array([math.sin(ph), math.cos(ph)]),
                                     IMU_LEVEL, -1.0)
        x, _ = build_input(snn, sens, linear=args.linear_encoding)
        x = x + bias_vec
        counts = torch.zeros(n_out)
        for s in range(args.substeps):
            if snn._weight_values is not w_ref:
                W = dense_weights(snn)
                W_out = W[:, out_ids]
                w_ref = snn._weight_values
            pre = snn.spikes.float().cpu()          # spikes that feed THIS step
            spk = snn.step(x).cpu()
            counts += spk[out_ids].float()
            if t < args.warmup:
                continue
            n_sub_stats += 1
            contrib = W_out * pre[:, None]          # [n, n_out]
            exc = (W_out > 0).float() * pre[:, None]
            inh = (W_out < 0).float() * pre[:, None]
            rec['exc_in'].append(float(exc.sum(0).mean()))
            rec['inh_in'].append(float(inh.sum(0).mean()))
            rec['I_net'].append(float(contrib.sum(0).mean()) * I_SCALE)
            V_out = snn.V[out_ids].cpu()
            rec['V_mean'].append(float(V_out.mean()))
            rec['V_max'].append(float(V_out.max()))
            rec['out_spk'].append(float(spk[out_ids].sum()))
            per_neuron_spk += spk[out_ids].float()
            for k, ids in sources.items():
                src_I[k].append(float(contrib[ids].sum(0).mean()) * I_SCALE)
                src_n_exc[k].append(float(exc[ids].sum(0).mean()))
            for k, ids in pops.items():
                if k in pop_spikes:
                    pop_spikes[k] += float(spk[ids.cpu()].sum())
        pushes = np.array([float(counts[j:j + half].sum()) for j in range(0, n_out, npm)])
        pulls = np.array([float(counts[j + half:j + npm].sum()) for j in range(0, n_out, npm)])
        ema_push += alpha * (pushes - ema_push)
        ema_pull += alpha * (pulls - ema_pull)
        if t >= args.warmup:
            for jj in range(n_joints):
                push, pull = pushes[jj], pulls[jj]
                if push + pull > 0:
                    ctrl_abs.append(abs((push - pull) / (args.substeps * half)))
                else:
                    ctrl_abs.append(0.0)
            norm = args.substeps * half
            variants = {
                'current': (pushes - pulls) / norm,
                'ref': np.clip((pushes - pulls) / (norm * r_ref), -1.0, 1.0),
                'ema': np.clip((ema_push - ema_pull) / (norm * r_ref), -1.0, 1.0),
            }
            phase_series.append(ph)
            for k, c in variants.items():
                dec[k]['series'].append(c.copy())
                dec[k]['abs'].extend(np.abs(c).tolist())
                if dec[k]['prev'] is not None:
                    dec[k]['jit'].extend(np.abs(c - dec[k]['prev']).tolist())
                dec[k]['prev'] = c

    m = lambda a: float(np.mean(a)) if a else 0.0
    p = lambda a, q: float(np.percentile(a, q)) if a else 0.0

    # ---- information test: R^2 of each decoder on the phase harmonics ----
    ph_arr = np.array(phase_series)

    def harmonics(ph):
        return np.column_stack([np.ones_like(ph), np.sin(ph), np.cos(ph),
                                np.sin(2 * ph), np.cos(2 * ph)])

    def r2_per_joint(Y, X):
        vals = []
        for jj in range(Y.shape[1]):
            y = Y[:, jj]
            var = float(np.var(y))
            if var <= 1e-12:
                vals.append(0.0)
                continue
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ coef
            vals.append(max(0.0, 1.0 - float(np.var(res)) / var))
        return vals

    NULL_FACTORS = (0.61, 0.79, 1.31, 1.53)
    r2 = {}
    for k, d in dec.items():
        if not len(ph_arr) or not d['series']:
            r2[k] = {'mean': 0.0, 'max': 0.0, 'null_mean': 0.0, 'null_max': 0.0}
            continue
        Y = np.array(d['series'])                  # [T, joints]
        vals = r2_per_joint(Y, harmonics(ph_arr))
        null_means, null_maxs = [], []
        for f in NULL_FACTORS:
            nv = r2_per_joint(Y, harmonics(ph_arr / f))
            null_means.append(float(np.mean(nv)))
            null_maxs.append(float(np.max(nv)))
        r2[k] = {'mean': float(np.mean(vals)), 'max': float(np.max(vals)),
                 'null_mean': float(np.mean(null_means)), 'null_max': float(np.max(null_maxs))}

    rates = {k: pop_spikes[k] / (pop_sizes[k] * max(1, n_sub_stats)) for k in pop_spikes}
    silent = int((per_neuron_spk == 0).sum())
    summary = {
        'biases': dict(biases),
        'encoding': {nm: float(v) for nm, v in zip(CHANNEL_NAMES, sens0)},
        'rates': rates,
        'output': {k: m(v) for k, v in rec.items()},
        'source_current': {k: m(v) for k, v in src_I.items()},
        'source_exc_spikes': {k: m(v) for k, v in src_n_exc.items()},
        'I_net_p95': p(rec['I_net'], 95),
        'silent_output_neurons': silent,
        'ctrl_abs_mean': m(ctrl_abs), 'ctrl_abs_p95': p(ctrl_abs, 95),
        'ctrl_abs_max': max(ctrl_abs) if ctrl_abs else 0.0,
        'n_substeps_stats': n_sub_stats,
        'decoders': {k: {'abs_mean': m(v['abs']), 'abs_p95': p(v['abs'], 95),
                         'jitter_mean': m(v['jit']),
                         'r2_phase_mean': r2[k]['mean'], 'r2_phase_max': r2[k]['max'],
                         'r2_null_mean': r2[k]['null_mean'], 'r2_null_max': r2[k]['null_max']}
                     for k, v in dec.items()},
        'linear_encoding': bool(args.linear_encoding),
    }

    if verbose:
        print()
        print(f'2. FIRING RATES  (spikes per neuron per substep, {n_sub_stats} substeps after warmup)')
        for k, r in rates.items():
            print(f'   {k:15s} n={pop_sizes[k]:4d}  rate {r:.4f}')
        print()
        print('3. OUTPUT LAYER DRIVE  (mean per output neuron per substep)')
        print(f'   incoming spikes  exc {m(rec["exc_in"]):.3f}   inh {m(rec["inh_in"]):.3f}')
        print(f'   net synaptic current  mean {m(rec["I_net"]):7.2f}   p95 {p(rec["I_net"], 95):7.2f}'
              f'   (bias not included)')
        for k in sources:
            print(f'     from {k:13s} current {m(src_I[k]):7.2f}   exc spikes {m(src_n_exc[k]):.3f}')
        print(f'   membrane V       mean {m(rec["V_mean"]):7.2f} mV   max-over-layer mean {m(rec["V_max"]):7.2f} mV'
              f'   (spike at +30)')
        print(f'   output spikes    {m(rec["out_spk"]):.3f} per substep on {n_out} neurons'
              f' = {m(rec["out_spk"]) / n_out:.4f} per neuron')
        print(f'   silent output neurons over the run: {silent} of {n_out}')
        print()
        print(f'4. DECODER  ({npm} neurons per joint, half={half}, {args.substeps} substeps)')
        print(f'   |ctrl| mean {summary["ctrl_abs_mean"]:.4f}   p95 {summary["ctrl_abs_p95"]:.4f}'
              f'   max {summary["ctrl_abs_max"]:.4f}')
        print(f'   x motor_scale {args.motor_scale}: mean {summary["ctrl_abs_mean"] * args.motor_scale:.4f}'
              f' rad added to the gait')
        print()
        print(f'5. DECODER VARIANTS  (offline on the same spikes; r_ref={r_ref}, ema_tau={args.ema_tau} control steps)')
        print(f'   {"variant":8s} {"|ctrl| mean":>11s} {"p95":>6s} {"jitter":>7s} {"x motor_scale":>14s}')
        for k, d in summary['decoders'].items():
            print(f'   {k:8s} {d["abs_mean"]:11.4f} {d["abs_p95"]:6.3f} {d["jitter_mean"]:7.4f}'
                  f' {d["abs_mean"] * args.motor_scale:11.4f} rad')
        print('   jitter = mean |ctrl(t) - ctrl(t-1)| per joint; a readout the gait can use needs')
        print('   |ctrl| well above the jitter.')
        print()
        print(f'6. INFORMATION TEST  (R^2 of ctrl on CPG phase harmonics, per joint;'
              f' period {args.period} control steps)')
        print(f'   {"variant":8s} {"R^2 mean":>9s} {"best":>6s}   | {"null mean":>9s} {"null best":>9s}')
        for k, d in summary['decoders'].items():
            print(f'   {k:8s} {d["r2_phase_mean"]:9.3f} {d["r2_phase_max"]:6.3f}   |'
                  f' {d["r2_null_mean"]:9.3f} {d["r2_null_max"]:9.3f}')
        print('   null = same regression on periods unrelated to the CPG (chance floor).')
        print('   Only R^2 clearly above the null counts as input reaching the output.')
    return summary


def main():
    ap = argparse.ArgumentParser(description='Probe what drives the Bittle SNN output layer (#312).')
    ap.add_argument('--steps', type=int, default=1000, help='control steps')
    ap.add_argument('--substeps', type=int, default=10, help='SNN substeps per control step')
    ap.add_argument('--warmup', type=int, default=100, help='control steps excluded from stats')
    ap.add_argument('--period', type=int, default=600,
                    help='CPG period in control steps (gait cycle ~600 at dt 0.002)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--motor-scale', type=float, default=0.3,
                    help='--snn-motor-scale of train_baby, for the decoder estimate')
    ap.add_argument('--bias', action='append', default=[],
                    help='POP=VALUE constant extra current on a population (repeatable)')
    ap.add_argument('--sweep', type=str, default=None,
                    help='population to sweep a bias over (uses --sweep-values)')
    ap.add_argument('--sweep-values', type=str, default='0,0.1,0.2,0.3,0.4,0.6,0.8',
                    help='comma-separated bias values for --sweep')
    ap.add_argument('--r-ref', type=float, default=0.05,
                    help='reference firing rate per substep for the decoder variants')
    ap.add_argument('--ema-tau', type=float, default=10.0,
                    help='EMA time constant in control steps for the ema decoder variant')
    ap.add_argument('--linear-encoding', action='store_true',
                    help='probe-only monotonic input code that keeps the sign (see docstring)')
    ap.add_argument('--json', type=str, default=None)
    args = ap.parse_args()

    biases = parse_bias(args.bias)

    if args.sweep is None:
        summary = run(args, biases, verbose=True)
        results = [summary]
    else:
        values = [float(v) for v in args.sweep_values.split(',') if v.strip()]
        results = []
        print(f'SWEEP bias on {args.sweep!r} over {values}'
              + (f'  (fixed: {biases})' if biases else ''))
        print(f'{args.steps} control steps x {args.substeps} substeps, warmup {args.warmup}, seed {args.seed}')
        print()
        hdr = (f'{"bias":>6} {"x10":>5} | {"out":>6} {"MH":>6} {"GrC":>6} {"GoC":>6} {"in":>6} |'
               f' {"I_syn":>6} {"V_out":>7} | {"spk/sub":>7} {"|ctrl|":>6} {"p95":>5} {"silent":>6}')
        print(hdr)
        print('-' * len(hdr))
        for v in values:
            b = dict(biases)
            b[args.sweep] = b.get(args.sweep, 0.0) + v
            s = run(args, b, verbose=False)
            r = s['rates']
            print(f'{v:6.2f} {v * I_SCALE:5.1f} | {r["output"]:6.4f} {r["motor_hidden"]:6.4f}'
                  f' {r["granule_cells"]:6.4f} {r["golgi_cells"]:6.4f} {r["input"]:6.4f} |'
                  f' {s["output"]["I_net"]:6.2f} {s["output"]["V_mean"]:7.2f} |'
                  f' {s["output"]["out_spk"]:7.3f} {s["ctrl_abs_mean"]:6.4f} {s["ctrl_abs_p95"]:5.3f}'
                  f' {s["silent_output_neurons"]:6d}')
            results.append(s)
        print()
        print('rates are spikes per neuron per substep; I_syn is the synaptic current into the')
        print('output layer without the bias; |ctrl| is the decoder output before motor_scale.')

    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump({'version': __version__, 'args': vars(args), 'results': results}, f, indent=2)
        print(f'\nJSON -> {args.json}')


if __name__ == '__main__':
    main()
