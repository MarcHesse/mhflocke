"""
Does R-STDP do anything? Isolated test without a body (read-only)
=================================================================
17.10.2026, logbook #339. After #318-#338 no goal-directed R-STDP correction
was found at the joints, not even with a repaired rule. This probe checks the
mechanism bottom-up, without MuJoCo, on the real Bittle network
(build_snn_from_profile) with realistic input (ON/OFF code, trot joint
targets from OpenCatController, CPG phase).

STEP 0  authority: how large can the decoded correction of one joint get?
        All push neurons of joint 0 get a strong current, pull neurons none;
        decoded with snn_io.decode_push_pull as in training (1.0 = full;
        the bridge scales 1.0 to 0.3 rad).

STEP 1  learning with a known reward: every control step the decoded value
        of joint 0 is read; reward = +1 if it is > 0 (push wins), else -1,
        given immediately (or --delay control steps later) to apply_rstdp
        with prediction_error = 0, so only the reward path is tested.
        A working R-STDP must move joint 0 towards push, and only joint 0.
        Sham: the same with a random +-1 reward -> no systematic shift.
        (0.1.4: reward 0 when joint 0 decodes to exactly 0, i.e. no spike.)

PASS (fixed before the first run):
  joint 0 mean (last 20 %) minus (first 20 %) >= +0.05 with the true reward,
  AND that shift is at least 3x the sham shift (absolute),
  AND the mean absolute shift of joints 1-7 is at most half of joint 0's.

Usage
-----
    py -3.11 scripts/probe_rstdp.py                       # old rule (defaults)
    py -3.11 scripts/probe_rstdp.py --repaired            # baseline + long eligibility
    py -3.11 scripts/probe_rstdp.py --repaired --delay 100
"""

__version__ = "0.1.9"
# 0.1.9 (29.11.2026, #361): --elig-decay D overrides the eligibility decay per
#        control step after --repaired (which sets 0.9998, time constant ~5000
#        steps). Tests whether a long trace blurs an immediate reward.
# 0.1.8: --w-max-mh-out: rstdp_w_max only on motor_hidden -> output
#        (snn_controller rstdp_w_max_projection); --full-scale F shows decoded
#        values also with snn_io full_scale F (display only -- the PASS rule
#        stays on the original scale, full_scale 1.0).
# 0.1.7: --w-max W (SNNConfig.rstdp_w_max) and --mf-out-scale S (multiply
#        the direct mossy_fibers -> output weights after building; probe only).
# 0.1.6: --input-gain G (gain of the ON/OFF code, as --snn-io-gain) and
#        --mh-tonic C (constant current on motor_hidden). Measured with 0.1.5:
#        synaptic drive into the output neurons ~0.14 per substep, MH share
#        0.027, while an external current of 1.0 is needed for ~1 spike in 50
#        substeps -- output spikes come mostly from noise (#339).
# 0.1.5: drive report (true reward run): mean synaptic current into the
#        output neurons per source population and the tonic current, first
#        vs last 20 %, plus firing rates (spikes per neuron per substep) of
#        input, granule_cells, motor_hidden, output.
# 0.1.4: reward 0 when neither push nor pull fired (decoded == 0). Until
#        0.1.3 that case gave -1, so with mostly silent output neurons the
#        network was punished almost every step and all weights fell. Test
#        bug found from the weight report, fixed openly (#339).
# 0.1.3: --causal sets SNNConfig.stdp_causal (snn_controller 0.5.5, #339).
# 0.1.2: weight change per projection (true reward run), and for joint 0 the
#        summed weight into its push and pull neuron, before -> after.
# 0.1.1: --n-output N overrides profile snn.n_output (Bittle profile: 16 =
#        1 push + 1 pull per joint); --output-tonic C adds a constant current
#        to all output neurons every substep (base activity for R-STDP).
__logbook__ = 358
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

from src.brain.snn_builder import build_snn_from_profile            # noqa: E402
from src.body.opencat_controller import OpenCatController            # noqa: E402
from src.brain.snn_io import encode_onoff_bittle, decode_push_pull   # noqa: E402

DT = 0.002


N_OUTPUT = None
OUTPUT_TONIC = 0.0
CAUSAL = False
INPUT_GAIN = 1.0
MH_TONIC = 0.0
W_MAX = 1.0
MF_OUT_SCALE = 1.0
W_MAX_MH_OUT = False
FULL_SCALE = 1.0
ELIG_DECAY = None


def build(seed, repaired):
    torch.manual_seed(seed)
    np.random.seed(seed)
    with open(os.path.join(REPO, 'creatures', 'bittle', 'profile.json'), 'r', encoding='utf-8') as f:
        profile = json.load(f)
    if N_OUTPUT is not None:
        profile.setdefault('snn', {})['n_output'] = int(N_OUTPUT)
    built = build_snn_from_profile(profile, n_actuators=8, device='cpu', verbose=False)
    snn = built.snn
    # 0.1.2: no synaptogenesis in this probe, so the synapse set stays fixed
    # and the weight report compares like with like.
    snn.config.synaptogenesis_interval = 0
    snn.config.stdp_causal = bool(CAUSAL)
    snn.config.rstdp_w_max = float(W_MAX)
    if W_MAX_MH_OUT:
        snn.config.rstdp_w_max_projection = ('motor_hidden', 'output')
    if MF_OUT_SCALE != 1.0:
        n = snn.config.n_neurons
        src = torch.zeros(n, dtype=torch.bool)
        dst = torch.zeros(n, dtype=torch.bool)
        mf_key = 'mossy_fibers' if 'mossy_fibers' in built.pops else 'input'
        src[built.pops[mf_key].cpu()] = True
        dst[built.pops['output'].cpu()] = True
        m = src[snn._weight_indices[0].cpu()] & dst[snn._weight_indices[1].cpu()]
        snn._weight_values[m.to(snn._weight_values.device)] *= MF_OUT_SCALE
        snn._dense_weights_dirty = True
    if repaired:
        snn.config.reward_baseline = True
        snn.config.eligibility_consume = 1.0
        snn._elig_decay = 0.9998
    if ELIG_DECAY is not None:
        snn._elig_decay = float(ELIG_DECAY)
    return snn, built


def authority(seed, substeps):
    snn, built = build(seed, False)
    out = built.pops['output'].cpu()
    n_per_joint = len(out) // 8
    half = n_per_joint // 2
    vals = []
    for cur in (1.0, 2.0, 5.0, 10.0):
        snn2, built2 = build(seed, False)
        out2 = built2.pops['output'].cpu()
        x = torch.zeros(snn2.config.n_neurons)
        x[out2] += OUTPUT_TONIC
        for jj in range(0, len(out2), n_per_joint):
            if jj == 0:
                x[out2[jj:jj + half]] = cur + OUTPUT_TONIC
        res = []
        for _ in range(200):
            counts = torch.zeros(snn2.config.n_neurons)
            for _ in range(substeps):
                counts += snn2.step(x).float().cpu()
            res.append(decode_push_pull(counts[out2], n_per_joint, substeps)[0])
        vals.append((cur, float(np.mean(res[50:]))))
    return n_per_joint, vals


def run(seed, substeps, steps, repaired, delay, sham, period):
    snn, built = build(seed, repaired)
    out = built.pops['output'].cpu()
    n_per_joint = len(out) // 8
    ctl = OpenCatController()
    ctl.set_gait('trot')
    rng = np.random.default_rng(seed + 1000)
    hist = []
    pending = []
    w0 = snn._weight_values.clone()
    idx0 = snn._weight_indices.clone()
    n_all = snn.config.n_neurons
    out_mask = torch.zeros(n_all, dtype=torch.bool)
    out_mask[out] = True
    pop_ids = {k: v.cpu() for k, v in built.pops.items()}
    src_of = {}
    pre_i = idx0[0].cpu()
    post_i = idx0[1].cpu()
    syn_to_out = out_mask[post_i]
    for name, ids in pop_ids.items():
        m = torch.zeros(n_all, dtype=torch.bool)
        m[ids] = True
        src_of[name] = syn_to_out & m[pre_i]
    drive = {name: [] for name in src_of}
    rates = {k: [] for k in ('input', 'granule_cells', 'motor_hidden', 'output') if k in pop_ids}
    for t in range(steps):
        joints = np.array(ctl.step(DT), dtype=np.float64)
        ph = 2 * math.pi * t / period
        x = encode_onoff_bittle(snn, joints, math.sin(ph), math.cos(ph), 0.0, 0.0, 0.0,
                                gain=INPUT_GAIN)
        if OUTPUT_TONIC:
            x[out] += OUTPUT_TONIC
        if MH_TONIC and 'motor_hidden' in pop_ids:
            x[pop_ids['motor_hidden']] += MH_TONIC
        counts = torch.zeros(snn.config.n_neurons)
        dstep = {name: 0.0 for name in src_of}
        for _ in range(substeps):
            prev = snn.spikes.float().cpu()
            wv = snn._weight_values.cpu()
            for name, m in src_of.items():
                if bool(m.any()):
                    dstep[name] += float((wv[m] * prev[pre_i[m]]).sum())
            counts += snn.step(x).float().cpu()
        if not sham:
            for name in src_of:
                drive[name].append(dstep[name] / (substeps * len(out)))
            for k in rates:
                rates[k].append(float(counts[pop_ids[k]].mean()) / substeps)
        dec = decode_push_pull(counts[out], n_per_joint, substeps)
        hist.append(dec)
        if sham:
            r = float(rng.choice([-1.0, 1.0])) if dec[0] != 0 else 0.0
        else:
            r = 1.0 if dec[0] > 0 else (-1.0 if dec[0] < 0 else 0.0)
        pending.append(r)
        if len(pending) > delay:
            snn.apply_rstdp(reward_signal=pending.pop(0), prediction_error=0.0)
        else:
            snn.apply_rstdp(reward_signal=0.0, prediction_error=0.0)
    h = np.array(hist)
    k = max(1, len(h) // 5)
    shift = h[-k:].mean(0) - h[:k].mean(0)
    if not sham:
        report_weights(snn, built, w0, idx0, n_per_joint)
        kk = max(1, steps // 5)
        print(f'  drive into output neurons (mean current per output neuron per substep; '
              f'tonic {OUTPUT_TONIC:g}):')
        for name, v in drive.items():
            if len(v) and (abs(np.mean(v[:kk])) > 1e-6 or abs(np.mean(v[-kk:])) > 1e-6):
                print(f'    from {name:16s} first {np.mean(v[:kk]):+.4f}  last {np.mean(v[-kk:]):+.4f}')
        print('  firing rate (spikes per neuron per substep), first -> last 20 %:')
        for k, v in rates.items():
            print(f'    {k:16s} {np.mean(v[:kk]):.4f} -> {np.mean(v[-kk:]):.4f}')
    return h, shift


def report_weights(snn, built, w0, idx0, n_per_joint):
    if snn._weight_indices.shape != idx0.shape or not torch.equal(snn._weight_indices, idx0):
        print('  (synapse set changed during the run -- synaptogenesis; weight report skipped)')
        return
    n = snn.config.n_neurons
    pop_of = np.full(n, '?', dtype=object)
    for name, ids in built.pops.items():
        pop_of[ids.cpu().numpy()] = name
    pre = idx0[0].cpu().numpy()
    post = idx0[1].cpu().numpy()
    dw = (snn._weight_values - w0).cpu().numpy()
    sums = {}
    for p, q, d in zip(pop_of[pre], pop_of[post], dw):
        key = (p, q)
        a = sums.setdefault(key, [0, 0.0, 0.0])
        a[0] += 1
        a[1] += abs(d)
        a[2] += d
    print('  weight change per projection (true reward run), only projections that changed:')
    for (p, q), (cnt, sabs, ssum) in sorted(sums.items(), key=lambda kv: -kv[1][1]):
        if sabs > 1e-9:
            print(f'    {p:>16s} -> {q:<16s} {cnt:6d} syn   sum|dw| {sabs:9.4f}   sum dw {ssum:+9.4f}')
    if not any(v[1] > 1e-9 for v in sums.values()):
        print('    none -- R-STDP changed no weight at all')
    out = built.pops['output'].cpu().numpy()
    half = n_per_joint // 2
    for label, ids in (('joint 0 push', out[:half]), ('joint 0 pull', out[half:n_per_joint])):
        m = np.isin(post, ids)
        print(f'    into {label}: {int(m.sum())} synapses, summed weight '
              f'{float(w0.cpu().numpy()[m].sum()):+.4f} -> '
              f'{float(snn._weight_values.cpu().numpy()[m].sum()):+.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repaired', action='store_true',
                    help='reward baseline on, eligibility decay 0.9998, consume 1.0')
    ap.add_argument('--delay', type=int, default=0, help='reward delay in control steps')
    ap.add_argument('--steps', type=int, default=5000, help='control steps')
    ap.add_argument('--substeps', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--period', type=int, default=480, help='gait period in control steps')
    ap.add_argument('--n-output', type=int, default=None,
                    help='override profile snn.n_output (16 = 1 push + 1 pull per joint)')
    ap.add_argument('--output-tonic', type=float, default=0.0,
                    help='constant current on all output neurons (base activity)')
    ap.add_argument('--input-gain', type=float, default=1.0,
                    help='gain of the ON/OFF input code (as --snn-io-gain)')
    ap.add_argument('--mh-tonic', type=float, default=0.0,
                    help='constant current on motor_hidden')
    ap.add_argument('--w-max', type=float, default=1.0,
                    help='SNNConfig.rstdp_w_max (bound of R-STDP weights)')
    ap.add_argument('--mf-out-scale', type=float, default=1.0,
                    help='multiply direct mossy_fibers -> output weights (probe only)')
    ap.add_argument('--w-max-mh-out', action='store_true',
                    help='apply --w-max only to motor_hidden -> output')
    ap.add_argument('--full-scale', type=float, default=1.0,
                    help='also show decoded values with snn_io full_scale (display only)')
    ap.add_argument('--causal', action='store_true',
                    help='SNNConfig.stdp_causal = True (pre-before-post potentiates, #339)')
    ap.add_argument('--elig-decay', type=float, default=None,
                    help='eligibility decay per control step, overrides --repaired (0.9998)')
    args = ap.parse_args()
    global N_OUTPUT, OUTPUT_TONIC, CAUSAL, INPUT_GAIN, MH_TONIC, W_MAX, MF_OUT_SCALE
    global W_MAX_MH_OUT, FULL_SCALE, ELIG_DECAY
    ELIG_DECAY = args.elig_decay
    N_OUTPUT = args.n_output
    OUTPUT_TONIC = float(args.output_tonic)
    CAUSAL = bool(args.causal)
    INPUT_GAIN = float(args.input_gain)
    MH_TONIC = float(args.mh_tonic)
    W_MAX = float(args.w_max)
    MF_OUT_SCALE = float(args.mf_out_scale)
    W_MAX_MH_OUT = bool(args.w_max_mh_out)
    FULL_SCALE = float(args.full_scale)
    print(f'w_max only on motor_hidden->output: {W_MAX_MH_OUT}, display full_scale {FULL_SCALE:g}')
    print(f'eligibility decay override: {ELIG_DECAY if ELIG_DECAY is not None else "none"}')
    print(f'input gain {INPUT_GAIN:g}, motor_hidden tonic {MH_TONIC:g}, '
          f'R-STDP w_max {W_MAX:g}, mossy_fibers->output x{MF_OUT_SCALE:g}')
    print(f'output neurons: {N_OUTPUT or "profile (16)"}, output tonic {OUTPUT_TONIC:g}, '
          f'STDP {"causal (#339)" if CAUSAL else "as before (anti-causal)"}')

    print('=== STEP 0: authority of joint 0 (push neurons driven, pull silent)')
    npj, vals = authority(args.seed, args.substeps)
    print(f'  {npj} output neurons per joint ({npj // 2} push, {npj // 2} pull)')
    for cur, v in vals:
        vs = min(1.0, v / FULL_SCALE)
        print(f'  drive current {cur:5.1f}: decoded joint 0 = {v:+.3f}  '
              f'(bridge: {v * 0.3:+.3f} rad = {math.degrees(v * 0.3):+.1f} deg)'
              + (f'   with full_scale {FULL_SCALE:g}: {vs:+.3f} = {math.degrees(vs * 0.3):+.1f} deg'
                 if FULL_SCALE != 1.0 else ''))

    rule = 'repaired (baseline, eligibility 0.9998, consume 1.0)' if args.repaired else 'defaults'
    print(f'\n=== STEP 1: learning, rule {rule}, delay {args.delay}, {args.steps} control steps')
    h_true, s_true = run(args.seed, args.substeps, args.steps, args.repaired, args.delay, False, args.period)
    h_sham, s_sham = run(args.seed, args.substeps, args.steps, args.repaired, args.delay, True, args.period)
    names = ['RF_sh', 'RF_kn', 'LF_sh', 'LF_kn', 'RR_sh', 'RR_kn', 'LR_sh', 'LR_kn']
    k = max(1, len(h_true) // 5)
    print('  decoded mean, first 20 % -> last 20 %, true reward / sham')
    for j, n in enumerate(names):
        print(f'    {n}: true {h_true[:k, j].mean():+.3f} -> {h_true[-k:, j].mean():+.3f} '
              f'({s_true[j]:+.3f})   sham {h_sham[:k, j].mean():+.3f} -> {h_sham[-k:, j].mean():+.3f} '
              f'({s_sham[j]:+.3f})')
    others = float(np.mean(np.abs(s_true[1:])))
    ok1 = s_true[0] >= 0.05
    ok2 = abs(s_true[0]) >= 3.0 * abs(s_sham[0])
    ok3 = others <= 0.5 * abs(s_true[0])
    if FULL_SCALE != 1.0:
        print(f'\n  (display only) joint 0 shift with full_scale {FULL_SCALE:g}: '
              f'{s_true[0] / FULL_SCALE:+.3f} = {math.degrees(s_true[0] / FULL_SCALE * 0.3):+.1f} deg '
              f'on the bridge; the rule below uses the original scale')
    print(f'\n  joint 0 shift {s_true[0]:+.3f} (>= +0.05: {"yes" if ok1 else "no"})')
    print(f'  vs sham {s_sham[0]:+.3f} (>= 3x: {"yes" if ok2 else "no"})')
    print(f'  other joints mean |shift| {others:.3f} (<= half of joint 0: {"yes" if ok3 else "no"})')
    print(f'\nRESULT: {"PASS" if (ok1 and ok2 and ok3) else "FAIL"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
