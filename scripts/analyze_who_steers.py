#!/usr/bin/env python3
"""
MH-FLOCKE — who actually steers? (2026-09-06)
==============================================
Run summaries up to v0.8.4.1 said "CPG 40% / SNN 60%", which read as if the
network did most of the driving. It did not mean that. In mujoco_creature the
mix is

    controls = cpg_cmd * cpg_weight + snn_correction

so 40% is the stroke the gait is damped to while the body stays upright, and a
correction is added on top -- scaled by motor_scale, 0.3 on the Bittle. The two numbers
are not shares of one pie.

This script answers the question with numbers from the log instead of from the
architecture. A turn IS a left/right asymmetry in the joint commands, and the
FLOG already carries that asymmetry at three points in the chain:

    asym_cpg    what the gait pattern asks for
    asym_snn    what is added on top of the damped CPG, after motor_scale
    asym_mixed  what survives into the motors

CORRECTION 11.10.2026 (logbook #318): asym_snn is NOT the network's output
layer. It is taken from _dbg_snn_controls, which is set AFTER
compute_corrections(), and CerebellarLearning.compute_corrections() ignores the
decoded output layer entirely. Without --snn-motor-path add, asym_snn is the
cerebellar (DCN) correction alone; with it, cerebellum plus the R-STDP output.
From train_baby 0.8.9 the FLOG also carries asym_rstdp, the R-STDP part alone
(0.0 when the path is off). The earlier reading "SNN share 1.4 %" (#311) was
the cerebellum's share.

Reports each one's magnitude, and the share of the correction in what is really
applied: the gait AFTER damping, which is asym_mixed - asym_snn. Up to 0.2.1 the
share was taken against the gait before damping and came out too small. Separately for the frames where a
tumble was running, because that is when the robot is supposed to be turning.
The asymmetry fields sit in the heavy FLOG frames only (every 1000 steps by
default), so a 10k run gives about 9 frames: enough for a level, not for a trend.

Read-only.

Usage (PowerShell, one line):
  py -3.11 scripts/analyze_who_steers.py creatures/bittle/v043_.../training_log.bin
"""

__version__ = "0.3.0"     # CPG vs cerebellum vs R-STDP contribution to steering
#   0.3.0 (28.12.2026): share against the damped gait (#467); no reading of a
#   correlation below 30 frames; frames without all three fields are left out.
#   0.2.0 (11.10.2026): asym_snn relabelled (cerebellum, #318), asym_rstdp row.
#   0.2.1 (11.10.2026): signed means (a drift is a persistent sign, not a size;
#   right = 0,1,4,5 minus left = 2,3,6,7, so negative = more on the left);
#   correlation skipped below 3 frames.
__logbook__ = 351
__status__  = "neu"        # active | veraltet | neu

import struct
import sys

import numpy as np
import msgpack


def frames(path):
    with open(path, 'rb') as f:
        if f.read(4) != b'FLOG':
            sys.exit(f'{path}: not a FLOG file')
        f.read(2 + 1)
        meta_len = struct.unpack('<I', f.read(4))[0]
        f.read(meta_len)
        while True:
            header = f.read(13)
            if len(header) < 13:
                return
            _ts, ftype, plen = struct.unpack('<dBI', header)
            payload = f.read(plen)
            if len(payload) < plen:
                return
            try:
                d = msgpack.unpackb(payload, raw=False)
            except Exception:
                continue
            if isinstance(d, dict):
                yield d


def main(path):
    rows, incomplete = [], {}
    for d in frames(path):
        if 'asym_cpg' not in d:
            continue
        lost = [k for k in ('asym_snn', 'asym_mixed') if k not in d]
        if lost:                       # never filled in with 0.0 (#468)
            for k in lost:
                incomplete[k] = incomplete.get(k, 0) + 1
            continue
        rows.append((
            int(d.get('step', 0)),
            float(d['asym_cpg']),
            float(d['asym_snn']),
            float(d['asym_mixed']),
            float(d.get('cpg_steering', d.get('steering', np.nan))),
            float(d.get('ob_tumbles', np.nan)),
            float(d.get('asym_rstdp', np.nan)),
        ))
    if incomplete:
        print(f'{path}\n  left out, field missing: '
              + ', '.join(f'{k} in {n} frames' for k, n in sorted(incomplete.items())))
    if len(rows) < 5:
        print(f'{path}\n  NOT MEASURABLE: {len(rows)} frames hold asym_cpg, asym_snn and asym_mixed.')
        return 0

    a = np.array(rows, dtype=float)
    step, cpg, snn, mixed, steer, tumbles = (a[:, 0], a[:, 1], a[:, 2],
                                             a[:, 3], a[:, 4], a[:, 5])
    rstdp = a[:, 6]
    has_rstdp = bool(np.isfinite(rstdp).any())
    rstdp_on = has_rstdp and float(np.nanmax(np.abs(rstdp))) > 0.0

    # A tumble is running where the cumulative tumble counter is about to rise, or
    # where the commanded steering is non-zero. The counter only tells us a tumble
    # STARTED, so use the steering command as the "turning now" mask.
    steer_known = np.isfinite(steer)
    turning = np.abs(np.nan_to_num(steer)) > 1e-6

    def block(mask, label):
        n = int(mask.sum())
        if n == 0:
            print(f'\n  {label}: no frames')
            return
        c, s, m = np.abs(cpg[mask]), np.abs(snn[mask]), np.abs(mixed[mask])
        g = np.abs(mixed[mask] - snn[mask])        # cpg * cpg_weight, the mix is linear
        tot = g.mean() + s.mean()
        share = f'{s.mean() / tot * 100.0:.1f}%' if tot > 0 else 'not defined, there is no asymmetry'
        print(f'\n  {label}  ({n} frames, {n / len(step) * 100:.0f}% of the run)')
        print(f'    mean |asym_cpg|   {c.mean():.5f}   <- the gait pattern (before cpg_weight)')
        print(f'    mean |gait|       {g.mean():.5f}   <- the gait as applied (after cpg_weight)')
        lbl = 'cerebellum + R-STDP output' if rstdp_on else 'cerebellum (DCN), #318'
        print(f'    mean |asym_snn|   {s.mean():.5f}   <- {lbl}')
        if rstdp_on:
            r = np.abs(rstdp[mask])
            r = r[np.isfinite(r)]
            if len(r):
                print(f'    mean |asym_rstdp| {r.mean():.5f}   <- R-STDP output layer alone')
        print(f'    mean |asym_mixed| {m.mean():.5f}   <- what reaches the motors')
        print(f'    share of the correction in what is applied: {share}')
        # Signed means: a persistent sign is what bends the course.
        sc, ss, sm = cpg[mask], snn[mask], mixed[mask]
        line = (f'    signed mean  cpg {sc.mean():+.5f}   snn {ss.mean():+.5f}'
                f'   mixed {sm.mean():+.5f}')
        if rstdp_on:
            rr = rstdp[mask]
            rr = rr[np.isfinite(rr)]
            if len(rr):
                line += f'   rstdp {rr.mean():+.5f}'
                pos = float((rr > 0).mean()) * 100.0
                line += f'  ({pos:.0f}% of frames > 0)'
        print(line)
        if n >= 3 and np.std(snn[mask]) > 1e-12 and np.std(cpg[mask]) > 1e-12:
            corr = float(np.corrcoef(cpg[mask], snn[mask])[0, 1])
            print(f'    correlation cpg vs snn: {corr:+.3f}', end='')
            if n < 30:
                print('   <- too few frames to read')
            elif corr < -0.3:
                print('   <- the correction works AGAINST the gait')
            elif corr > 0.3:
                print('   <- the correction reinforces the gait')
            else:
                print('   <- unrelated')

    print(f'{path}\n  {len(step)} frames with asymmetry data, '
          f'steps {int(step[0])}..{int(step[-1])}')
    seen = tumbles[np.isfinite(tumbles)]
    print(f'  tumbles over the run: {int(seen.max()) if len(seen) else "not in the log"}')
    if not has_rstdp:
        print('  FLOG has no asym_rstdp (written before train_baby 0.8.9): asym_snn = cerebellum')
    elif not rstdp_on:
        print('  asym_rstdp is 0 throughout: --snn-motor-path off, asym_snn = cerebellum only')
    else:
        print('  --snn-motor-path add: asym_snn = cerebellum + R-STDP, asym_rstdp = R-STDP alone')
    block(np.ones_like(turning, dtype=bool), 'WHOLE RUN')
    if steer_known.any():
        block(turning, 'WHILE A STEERING COMMAND IS ACTIVE')
        block(steer_known & ~turning, 'WHILE NO STEERING COMMAND IS ACTIVE')
    else:
        print('\n  The steering command is not in the log: no split into turning and straight.')

    print('\n  READING')
    print('    The turn is a left/right asymmetry in the joint commands. Compare')
    print('    |gait| with asym_snn: the larger one contributes more to the asymmetry.')
    print('    If asym_snn is orders of magnitude below, the curve is')
    print('    classical control -- the state machine picking a moment, and OpenCat\'s')
    print('    stored turn tables doing the motion. Before #318 the R-STDP output layer')
    print('    did not reach the simulated joints at all; asym_rstdp shows whether it')
    print('    does now and how large its part is.')
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1]))
