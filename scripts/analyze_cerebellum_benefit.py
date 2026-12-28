"""
What does the cerebellum actually do for the body? (read-only)
==============================================================
11.10.2026, logbook #322. The run summary reports "PF->PkC weight", the mean
strength of the parallel-fibre synapses. That measures how MUCH the cerebellum
changes, not whether what it learns helps: with the simulator's rate_encode
input (nearly constant current on every mossy fibre) the weights grew most,
although that input carries almost no information. This script looks at
consequences instead, so that runs with and without cerebellum (--no-cerebellum)
or with different input codes can be compared on what matters.

From the dense frames (type 0x04, every 10 steps):
  roll rate, pitch rate, yaw rate of the torso (free-joint qvel[3:6], body
  frame, rad/s) -- RMS per segment; tilt from the quaternion (deg).
From the rich frames (type 0x02, every 1000 steps):
  cf_magnitude (climbing-fibre error the cerebellum learns from),
  vestibular_error, correction_mag (size of the cerebellar correction),
  gait_quality. Few points per run (about 9 per 10k); trends need 50k.

Each run is split into three equal segments (early / middle / late), so a
learning effect shows as a change from early to late.

Usage
-----
    py -3.11 scripts/analyze_cerebellum_benefit.py <flog>
    py -3.11 scripts/analyze_cerebellum_benefit.py <flog_with> <flog_without>
"""

__version__ = "0.1.0"
__logbook__ = 347
__status__ = "neu"

import math
import struct
import sys

import numpy as np

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

FRAME_TRAINING = 0x02
FRAME_CREATURE = 0x04
RICH_KEYS = ('cf_magnitude', 'vestibular_error', 'correction_mag', 'gait_quality')


def parse(path):
    rich, dense = [], []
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
            if ftype not in (FRAME_TRAINING, FRAME_CREATURE):
                continue
            try:
                d = msgpack.unpackb(payload, raw=False, strict_map_key=False)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            if ftype == FRAME_TRAINING and 'cf_magnitude' in d:
                rich.append(d)
            elif ftype == FRAME_CREATURE and 'vel' in d and 'pos' in d:
                dense.append(d)
    return rich, dense


def dense_metrics(dense):
    """Arrays: step, roll_rate, pitch_rate, yaw_rate, tilt_deg."""
    st, rr, pr, yr, tl = [], [], [], [], []
    for d in dense:
        v = d['vel']
        p = d['pos']
        if len(v) < 6 or len(p) < 7:
            continue
        st.append(int(d.get('step', 0)))
        rr.append(float(v[3]))
        pr.append(float(v[4]))
        yr.append(float(v[5]))
        w, x, y, z = (float(p[3]), float(p[4]), float(p[5]), float(p[6]))
        up = 1.0 - 2.0 * (x * x + y * y)
        tl.append(math.degrees(math.acos(max(-1.0, min(1.0, up)))))
    return (np.array(st), np.array(rr), np.array(pr), np.array(yr), np.array(tl))


def thirds(n):
    if n < 3:
        return [slice(0, n)] * 3
    a, b = n // 3, 2 * n // 3
    return [slice(0, a), slice(a, b), slice(b, n)]


def rms(a):
    return float(np.sqrt(np.mean(a * a))) if len(a) else float('nan')


def summarize(path):
    rich, dense = parse(path)
    st, rr, pr, yr, tl = dense_metrics(dense)
    out = {'path': path, 'n_dense': len(st), 'n_rich': len(rich)}
    # skip the first 500 steps (settling from the keyframe)
    keep = st >= 500 if len(st) else np.array([], dtype=bool)
    st, rr, pr, yr, tl = st[keep], rr[keep], pr[keep], yr[keep], tl[keep]
    seg = thirds(len(st))
    out['dense'] = []
    for s in seg:
        out['dense'].append({
            'steps': (int(st[s][0]) if len(st[s]) else 0, int(st[s][-1]) if len(st[s]) else 0),
            'roll_rms': rms(rr[s]), 'pitch_rms': rms(pr[s]), 'yaw_rms': rms(yr[s]),
            'tilt_mean': float(np.mean(tl[s])) if len(tl[s]) else float('nan'),
            'tilt_p95': float(np.percentile(tl[s], 95)) if len(tl[s]) else float('nan'),
        })
    rseg = thirds(len(rich))
    out['rich'] = []
    for s in rseg:
        part = rich[s]
        row = {'n': len(part)}
        for k in RICH_KEYS:
            vals = [float(r.get(k, np.nan)) for r in part]
            vals = [v for v in vals if np.isfinite(v)]
            row[k] = float(np.mean(vals)) if vals else float('nan')
        out['rich'].append(row)
    return out


def print_one(s, label):
    print(f"\n=== {label}: {s['path']} ===")
    print(f"  dense frames {s['n_dense']}, rich frames {s['n_rich']} (first 500 steps skipped)")
    print('  BODY (dense frames)          early      middle     late')
    names = [('roll rate RMS  rad/s', 'roll_rms'), ('pitch rate RMS rad/s', 'pitch_rms'),
             ('yaw rate RMS   rad/s', 'yaw_rms'), ('tilt mean      deg', 'tilt_mean'),
             ('tilt p95       deg', 'tilt_p95')]
    for nm, k in names:
        print(f"  {nm:26s} " + '  '.join(f"{seg[k]:9.4f}" for seg in s['dense']))
    print('  CEREBELLUM (rich frames)     early      middle     late')
    for k in RICH_KEYS:
        print(f"  {k:26s} " + '  '.join(f"{seg[k]:9.4f}" for seg in s['rich']))
    print('  (rich-frame segments hold ' + ', '.join(str(seg['n']) for seg in s['rich']) + ' points)')


def main(argv):
    if len(argv) < 2 or len(argv) > 3:
        print(__doc__)
        return 1
    a = summarize(argv[1])
    print_one(a, 'RUN A')
    if len(argv) == 3:
        b = summarize(argv[2])
        print_one(b, 'RUN B')
        print('\n=== A minus B, late segment (negative = A calmer / smaller) ===')
        for k in ('roll_rms', 'pitch_rms', 'yaw_rms', 'tilt_mean', 'tilt_p95'):
            da = a['dense'][2][k] - b['dense'][2][k]
            rel = da / b['dense'][2][k] * 100 if b['dense'][2][k] else float('nan')
            print(f"  {k:12s} {da:+9.4f}   ({rel:+6.1f} %)")
    print('\nReading: whether the cerebellum helps takes two runs that differ in nothing else,')
    print('one with and one without it, and several seeds. Calmer means lower roll/pitch rate')
    print('RMS and less tilt. One run alone, or a falling cf_magnitude, does not show it.')
    print('Weights (PF->PkC) are not a benefit measure.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
