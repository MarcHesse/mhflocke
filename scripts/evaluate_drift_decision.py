"""
Drift compensation test, step B: apply the rule fixed before the runs (read-only)
================================================================================
17.10.2026. Finds the runs itself from run_config.json (no paths to copy):
A = --servo-gain set, vestibular yaw threshold default (0.3);
B = --servo-gain set, vestibular yaw threshold below 0.3.
Only runs with --steps 50000, --snn-io hardware and a --seed are considered;
for each seed the newest A and newest B are used.

Rule (fixed before the runs):
  B PASSES if |course rate| in the middle AND late third is at most half of
  A's, in ALL seeds. Pass -> the learning signal carries, next step hardware.
  No pass -> check once whether R-STDP is moved by the reward part at all,
  otherwise no further variants.

Usage
    py -3.11 scripts/evaluate_drift_decision.py
    py -3.11 scripts/evaluate_drift_decision.py --seeds 42 43 44
"""

__version__ = "0.1.2"
# 0.1.2: --round3 selects only runs with --rstdp-causal (repaired R-STDP
#        pathway, logbook #341); round 2 (--repaired) then excludes them.
# 0.1.1: --repaired selects only runs with --pe-blend 0 (logbook #337), and
#        without it only runs where pe_blend was not set, so both rounds
#        stay separable.
__logbook__ = 354
__status__ = "neu"

import argparse
import glob
import json
import os
import sys

REPAIRED = False
ROUND3 = False
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import analyze_course_drift as acd   # noqa: E402


def find_runs(seeds):
    runs = {}
    for rc in glob.glob(os.path.join(REPO, 'creatures', 'bittle', 'v043_*', 'run_config.json')):
        try:
            with open(rc, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
        except Exception:
            continue
        a = cfg.get('args', {})
        if not a.get('servo_gain') or int(a.get('steps', 0)) != 50000:
            continue
        if a.get('snn_io') != 'hardware' or a.get('seed') is None:
            continue
        seed = int(a['seed'])
        if seed not in seeds:
            continue
        repaired = a.get('pe_blend') is not None and float(a['pe_blend']) == 0.0
        if repaired != REPAIRED:
            continue
        if bool(a.get('rstdp_causal', False)) != ROUND3:
            continue
        variant = 'B' if float(a.get('vestibular_yaw_threshold', 0.3)) < 0.3 else 'A'
        flog = os.path.join(os.path.dirname(rc), 'training_log.bin')
        if not os.path.exists(flog):
            continue
        key = (seed, variant)
        mt = os.path.getmtime(rc)
        if key not in runs or mt > runs[key][0]:
            runs[key] = (mt, flog)
    return {k: v[1] for k, v in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--repaired', action='store_true',
                    help='round 2: runs with --pe-blend 0 (repaired R-STDP, #337)')
    ap.add_argument('--round3', action='store_true',
                    help='round 3: runs with --rstdp-causal (repaired pathway, #341)')
    args = ap.parse_args()
    global REPAIRED, ROUND3
    ROUND3 = bool(args.round3)
    REPAIRED = bool(args.repaired) or ROUND3
    runs = find_runs(set(args.seeds))
    missing = [(s, v) for s in args.seeds for v in 'AB' if (s, v) not in runs]
    if missing:
        sys.exit(f'missing runs (seed, variant): {missing}')
    print('course rate deg/s (negative = turning right), |B| / |A| per third')
    print(f'{"seed":>5} {"third":>7} {"A":>8} {"B":>8} {"ratio":>7}')
    ok_all = True
    for s in args.seeds:
        res = {}
        for v in 'AB':
            print(f'  seed {s} {v}: {os.path.relpath(runs[(s, v)], REPO)}')
            res[v] = acd.report(runs[(s, v)], 480, 1000)
        for third in ('middle', 'late'):
            a, b = res['A'][third], res['B'][third]
            ratio = abs(b) / abs(a) if abs(a) > 1e-9 else float('inf')
            ok = ratio <= 0.5
            ok_all &= ok
            print(f'{s:>5} {third:>7} {a:+8.3f} {b:+8.3f} {ratio:7.2f} {"ok" if ok else "--"}')
    print()
    if ok_all:
        print('DECISION: B passes -> the learning signal carries the drift; next step hardware.')
    else:
        print('DECISION: B does not pass -> check once whether R-STDP is moved by the reward part '
              '(pe_blend); otherwise no further variants.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
