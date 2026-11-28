"""
Cerebellum decision test: apply the stop rule fixed before the runs (read-only)
===============================================================================
17.10.2026, logbook #333, task #108.

Rule (fixed in the session briefing of 11.10. before any run):
  A sign variant PASSES if, against the run without cerebellum of the same
  seed, roll rate RMS AND pitch rate RMS (late third,
  analyze_cerebellum_benefit) are lower by at least 5 % in ALL seeds.
  Pass -> that variant becomes the Bittle default, next step hardware.
  No pass -> cerebellum parked for the Bittle, bridge without --cerebellum,
  no further variants.

Usage: 9 FLOG paths, per seed in the order  no-cb, sign +1, sign -1
    py -3.11 scripts/evaluate_cb_decision.py s42_no s42_p s42_m s43_no s43_p s43_m s44_no s44_p s44_m
"""

__version__ = "0.1.0"
__logbook__ = 353
__status__ = "neu"

import os
import re
import subprocess
import sys

THRESHOLD = -5.0   # percent; must be <= this for roll AND pitch in every seed
HERE = os.path.dirname(os.path.abspath(__file__))
RX = re.compile(r'^\s*(roll_rms|pitch_rms|yaw_rms|tilt_mean|tilt_p95)\s+\S+\s+\(\s*([+-]?[\d.]+)\s*%\)',
                re.M)


def compare(a, b):
    out = subprocess.run([sys.executable, os.path.join(HERE, 'analyze_cerebellum_benefit.py'), a, b],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f'analyze_cerebellum_benefit failed for {a}:\n{out.stderr}')
    vals = {k: float(v) for k, v in RX.findall(out.stdout)}
    if 'roll_rms' not in vals or 'pitch_rms' not in vals:
        sys.exit(f'could not read the comparison for {a}:\n{out.stdout[-800:]}')
    return vals


def main():
    paths = sys.argv[1:]
    if len(paths) != 9:
        sys.exit(__doc__)
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f'not found: {p}')
    seeds = [paths[i:i + 3] for i in range(0, 9, 3)]
    res = {'+1': [], '-1': []}
    print('late third, cerebellum minus no cerebellum (negative = calmer)')
    print(f'{"seed":>5} {"sign":>5} {"roll":>8} {"pitch":>8} {"yaw":>8} {"tilt":>8} {"tilt p95":>9}')
    for k, (no, plus, minus) in enumerate(seeds, 1):
        for sign, f in (('+1', plus), ('-1', minus)):
            v = compare(f, no)
            res[sign].append(v)
            print(f'{k:>5} {sign:>5} {v["roll_rms"]:+7.1f}% {v["pitch_rms"]:+7.1f}% '
                  f'{v.get("yaw_rms", float("nan")):+7.1f}% {v.get("tilt_mean", float("nan")):+7.1f}% '
                  f'{v.get("tilt_p95", float("nan")):+8.1f}%')
    print()
    passed = []
    for sign, lst in res.items():
        ok = all(v['roll_rms'] <= THRESHOLD and v['pitch_rms'] <= THRESHOLD for v in lst)
        print(f'sign {sign}: {"PASS" if ok else "no pass"} '
              f'(needs roll and pitch <= {THRESHOLD:.0f} % in all 3 seeds)')
        if ok:
            passed.append(sign)
    print()
    if passed:
        print(f'DECISION: sign {" and ".join(passed)} passes -> Bittle default, next step hardware.')
    else:
        print('DECISION: no variant passes -> cerebellum parked for the Bittle, '
              'bridge without --cerebellum, no further variants.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
