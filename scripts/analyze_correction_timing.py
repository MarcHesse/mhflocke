"""
When does the cerebellar correction happen? (read-only)
=======================================================
11.10.2026, logbook #324. With the Bittle climbing-fibre mapping the
cerebellum still makes the torso less calm than no cerebellum, and the sign of
the mapping makes no difference. Candidate: climbing fibres are pulsed (balance
errors every 50 steps), each pulse raises Purkinje calcium, and when it decays
the DCN fires a rebound burst (gain 5). That would give correction kicks at
10 Hz regardless of their direction.

This script reads the per-joint correction that train_baby writes into the
dense frames (cb_corr, and rstdp_corr if present; train_baby 0.8.9, #324) and
averages its size over the phase of the 50-step climbing-fibre schedule
(step % 50). A flat profile means a smooth correction; a peak a few steps
after phase 0 means kicks locked to the pulses.

0.2.0: if the dense frames also carry cpg_sc (sin, cos of the CPG phase,
train_baby 0.8.9 from 11.10.2026 evening), each joint's correction is
regressed on the first two harmonics of the GAIT phase. R^2 = share of the
correction that follows the gait; 'locked amp' = standard deviation of that
gait-locked part in radians, i.e. how large a phase-timed correction is.
Null: the same regression on the unwrapped phase divided by 0.61 / 0.79 /
1.31 / 1.53. A cerebellum that learned gait-timed corrections shows R^2
clearly above the null and a locked amplitude well above zero.

0.2.1: the gait-phase regression is also run per third of the run (early /
middle / late). A gait-locked correction can come from untrained parallel-
fibre weights alone (granule cells carry the phase, #326); learning shows as
a locked amplitude or R^2 that changes from early to late.

Needs dense frames on every step for full resolution:
    train_baby ... --record-interval 1
With the default interval (10) only five phases are visible.

Usage
-----
    py -3.11 scripts/analyze_correction_timing.py <flog>
    py -3.11 scripts/analyze_correction_timing.py <flog> --period 50 --skip 3000
"""

__version__ = "0.2.1"
__logbook__ = 348
__status__ = "neu"

import argparse
import struct
import sys

import numpy as np

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

FRAME_CREATURE = 0x04
NAMES = ['RF_sh', 'RF_kn', 'LF_sh', 'LF_kn', 'RR_sh', 'RR_kn', 'LR_sh', 'LR_kn']


def parse(path, key):
    st, v, _ = parse_with_phase(path, key)
    return st, v


def parse_with_phase(path, key):
    steps, vals, phs = [], [], []
    with open(path, 'rb') as f:
        if f.read(4) != b'FLOG':
            sys.exit(f"{path}: not a FLOG")
        f.read(3)
        mlen = struct.unpack('<I', f.read(4))[0]
        f.read(mlen)
        while True:
            h = f.read(13)
            if len(h) < 13:
                break
            _ts, ftype, plen = struct.unpack('<dBI', h)
            payload = f.read(plen)
            if len(payload) < plen:
                break
            if ftype != FRAME_CREATURE:
                continue
            try:
                d = msgpack.unpackb(payload, raw=False, strict_map_key=False)
            except Exception:
                continue
            if isinstance(d, dict) and key in d:
                v = d[key]
                if isinstance(v, (list, tuple)) and len(v) >= 8:
                    steps.append(int(d.get('step', 0)))
                    vals.append([float(x) for x in v[:8]])
                    sc = d.get('cpg_sc')
                    if isinstance(sc, (list, tuple)) and len(sc) >= 2:
                        phs.append(float(np.arctan2(float(sc[0]), float(sc[1]))))
                    else:
                        phs.append(np.nan)
    return np.array(steps), np.array(vals), np.array(phs)


def _harm(ph):
    return np.column_stack([np.ones_like(ph), np.sin(ph), np.cos(ph),
                            np.sin(2 * ph), np.cos(2 * ph)])


def _fit(y, X):
    var = float(np.var(y))
    if var <= 1e-14:
        return 0.0, 0.0
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    r2 = max(0.0, 1.0 - float(np.var(y - fitted)) / var)
    return r2, float(np.std(fitted - coef[0]))


def gait_phase_report(path, key, skip):
    st, v, ph = parse_with_phase(path, key)
    if len(st) == 0 or np.all(np.isnan(ph)):
        return
    keep = (st >= skip) & np.isfinite(ph)
    st, v, ph = st[keep], v[keep], ph[keep]
    if len(st) < 200:
        return
    unw = np.unwrap(ph)
    X = _harm(ph)
    r2s, amps = [], []
    for j in range(8):
        r2, amp = _fit(v[:, j], X)
        r2s.append(r2)
        amps.append(amp)
    nulls = []
    for f in (0.61, 0.79, 1.31, 1.53):
        Xn = _harm(unw / f)
        nulls.append(max(_fit(v[:, j], Xn)[0] for j in range(8)))
    print(f"  {key} vs GAIT phase (cpg_sc), {len(st)} frames:")
    print("    " + "  ".join(f"{n}:R2 {r:.2f}" for n, r in zip(NAMES, r2s)))
    print("    " + "  ".join(f"{n}:{a:.4f}" for n, a in zip(NAMES, amps)) + "  (locked amp, rad)")
    print(f"    mean R2 {np.mean(r2s):.3f}, best {np.max(r2s):.3f}  |  null best over joints, max of 4: "
          f"{np.max(nulls):.3f}")
    n = len(st)
    cuts = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
    print("    per third     steps            mean R2   mean locked amp   max locked amp")
    for name, (a, b) in zip(('early ', 'middle', 'late  '), cuts):
        Xs = _harm(ph[a:b])
        res = [_fit(v[a:b, j], Xs) for j in range(8)]
        r2m = float(np.mean([r[0] for r in res]))
        am = [r[1] for r in res]
        print(f"    {name}   {st[a]:6d}-{st[b - 1]:6d}   {r2m:8.3f}   {np.mean(am):15.5f}   {np.max(am):14.5f}")


def report(path, key, period, skip):
    st, v = parse(path, key)
    if len(st) == 0:
        print(f"  {key}: not in the dense frames (run with train_baby 0.8.9 or later)")
        return
    keep = st >= skip
    st, v = st[keep], v[keep]
    if len(st) < period:
        print(f"  {key}: only {len(st)} frames after step {skip}")
        return
    interval = int(np.median(np.diff(st))) if len(st) > 1 else 0
    phase = st % period
    mag = np.abs(v).mean(axis=1)
    print(f"\n  {key}: {len(st)} frames, interval {interval} steps, from step {st[0]}")
    print(f"  overall mean |corr| {mag.mean():.5f}, max {mag.max():.5f}")
    bins = sorted(set(phase.tolist()))
    prof = np.array([mag[phase == b].mean() for b in bins])
    print(f"  mean |corr| (all joints) by phase of the {period}-step climbing-fibre schedule:")
    top = prof.max() if prof.max() > 0 else 1.0
    for b, p in zip(bins, prof):
        bar = '#' * int(round(40 * p / top))
        print(f"    phase {b:3d}  {p:.5f}  {bar}")
    peak = bins[int(np.argmax(prof))]
    mid = np.median(prof)
    if prof.max() <= 0:
        print("  no peak: the correction is 0 throughout")
    else:
        print(f"  peak at phase {peak}, peak / median = " + (f"{prof.max() / mid:.2f}" if mid > 0 else "not defined"))
    # step-to-step change: kicks show as large jumps
    if interval == 1:
        dv = np.abs(np.diff(v, axis=0)).mean(axis=1)
        dph = phase[1:]
        jump = np.array([dv[dph == b].mean() for b in bins])
        jb = bins[int(np.argmax(jump))]
        print(f"  mean |change per step| peaks at phase {jb} "
              f"({jump.max():.5f} vs median {np.median(jump):.5f})")
    print("  per joint, RMS of the correction:")
    print("    " + "  ".join(f"{n}:{float(np.sqrt((v[:, i] ** 2).mean())):.4f}" for i, n in enumerate(NAMES)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('flog')
    ap.add_argument('--period', type=int, default=50, help='climbing-fibre pulse period in steps')
    ap.add_argument('--skip', type=int, default=3000,
                    help='skip the first N steps (cerebellar ramp is 3000 steps)')
    args = ap.parse_args()
    print(f"=== {args.flog} ===")
    for key in ('cb_corr', 'rstdp_corr'):
        report(args.flog, key, args.period, args.skip)
    print()
    for key in ('cb_corr', 'rstdp_corr'):
        gait_phase_report(args.flog, key, args.skip)
    print("\nReading: a flat phase profile = smooth correction. A clear peak a few steps")
    print("after phase 0, and the largest step-to-step change near it, = kicks locked to")
    print("the climbing-fibre pulses.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
