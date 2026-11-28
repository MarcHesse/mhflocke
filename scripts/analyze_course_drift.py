"""
Course drift from the body's path (read-only)
==============================================
17.10.2026. Measures how fast the robot's course turns, from the torso
position in the dense FLOG frames: the direction of travel is taken over one
gait cycle (default 480 control steps), unwrapped, and its slope gives the
course rate in deg/s, per third of the run and overall. Also the curvature in
deg per metre travelled.

Used for the servo-offset drift test: a miscalibrated servo should give a
steady course rate with a constant sign; a learning system that compensates it
should bring the rate down from early to late.

Usage
-----
    py -3.11 scripts/analyze_course_drift.py <flog> [<flog> ...]
    py -3.11 scripts/analyze_course_drift.py <flog> --window 480 --skip 1000
"""

__version__ = "0.1.0"
__logbook__ = 349
__status__ = "neu"

import argparse
import math
import struct
import sys

import numpy as np

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

FRAME_CREATURE = 0x04
POS_KEYS = ('center_of_mass', 'com', 'pos', 'position')


def read_header_dt(f):
    if f.read(4) != b'FLOG':
        return None, None
    f.read(3)
    mlen = struct.unpack('<I', f.read(4))[0]
    raw = f.read(mlen)
    dt = 0.002
    try:
        meta = msgpack.unpackb(raw, raw=False, strict_map_key=False)
        if isinstance(meta, dict):
            dt = float(meta.get('timestep', meta.get('dt', dt)) or dt)
    except Exception:
        pass
    return True, dt


def parse(path):
    steps, xy = [], []
    with open(path, 'rb') as f:
        ok, dt = read_header_dt(f)
        if not ok:
            sys.exit(f'{path}: not a FLOG')
        key = None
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
            if not isinstance(d, dict):
                continue
            if key is None:
                key = next((k for k in POS_KEYS if k in d), None)
                if key is None:
                    continue
            p = d.get(key)
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                steps.append(int(d.get('step', len(steps))))
                xy.append((float(p[0]), float(p[1])))
    return np.array(steps), np.array(xy), dt, key


def course_rate(st, xy, dt, window, a, b):
    """Slope of the unwrapped travel direction in deg/s over frames a..b."""
    sel = np.arange(a, b)
    if len(sel) < 3:
        return float('nan'), float('nan'), float('nan')
    frame_step = max(1, int(np.median(np.diff(st))))
    half = max(1, int(window / frame_step / 2))
    th, tt, dist = [], [], []
    for i in sel:
        i0, i1 = i - half, i + half
        if i0 < 0 or i1 >= len(xy):
            continue
        d = xy[i1] - xy[i0]
        if np.hypot(*d) < 1e-4:
            continue
        th.append(math.atan2(d[1], d[0]))
        tt.append(st[i] * dt)
    if len(th) < 3:
        return float('nan'), float('nan'), float('nan')
    th = np.unwrap(np.array(th))
    tt = np.array(tt)
    slope = np.polyfit(tt, th, 1)[0]                      # rad/s
    path = float(np.sum(np.hypot(*np.diff(xy[a:b], axis=0).T)))
    turned = float(th[-1] - th[0])
    curv = math.degrees(turned) / path if path > 1e-6 else float('nan')
    return math.degrees(slope), curv, path


def report(path, window, skip):
    st, xy, dt, key = parse(path)
    if len(st) < 10:
        print(f'{path}: no torso positions in the dense frames')
        return None
    keep = st >= skip
    st, xy = st[keep], xy[keep]
    n = len(st)
    cuts = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
    print(f'=== {path}')
    print(f'  {n} frames from step {st[0]}, field "{key}", dt {dt:g}, window {window} steps')
    out = {}
    for name, (a, b) in zip(('early', 'middle', 'late'), cuts):
        r, c, p = course_rate(st, xy, dt, window, a, b)
        out[name] = r
        print(f'  {name:6s} steps {st[a]:6d}-{st[b - 1]:6d}  course rate {r:+7.3f} deg/s  '
              f'curvature {c:+7.1f} deg/m  path {p:6.3f} m')
    r, c, p = course_rate(st, xy, dt, window, 0, n)
    out['all'] = r
    net = xy[-1] - xy[0]
    print(f'  all                         course rate {r:+7.3f} deg/s  curvature {c:+7.1f} deg/m  '
          f'path {p:6.3f} m, net {np.hypot(*net):.3f} m')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('flogs', nargs='+')
    ap.add_argument('--window', type=int, default=480, help='control steps, one gait cycle')
    ap.add_argument('--skip', type=int, default=1000, help='skip the first N steps (stand-up)')
    args = ap.parse_args()
    for p in args.flogs:
        report(p, args.window, args.skip)
    print('\nPositive = turning left (counter-clockwise seen from above).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
