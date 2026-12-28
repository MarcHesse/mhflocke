"""
Substrate health over the course of a run.

Shows how many neurons fire at all, how the rate compares to the homeostatic target,
where the thresholds move, and whether the homeostasis had any part in it.

For Izhikevich neurons `_homeostatic_update` sets its own adjustment to zero, and on the
Bittle every population is Izhikevich. The field snn_adapt_max shows what was really
applied, so the cross-check below does not have to be guessed.

A field the log does not hold is shown as a dash.

Usage:
    py -3.11 scripts/analyze_substrate_health.py <flog> [<flog2> ...]
"""
import sys
import struct

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

FRAME_TRAINING = 0x02
TARGET = 0.05          # snn_controller SNNConfig.target_firing_rate
MIN_WINDOW = 100       # below this the counting window is too short -> noise.
                       # NOTE: measured on a --snn-substeps 10 run the window
                       # never exceeds 190 and resets there, so the homeostatic
                       # interval in practice is ~200 SNN steps, not the 1000 in
                       # SNNConfig. A default of 200 filtered out every frame.
BUCKETS = 10


def parse(path):
    rows = []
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
            if len(payload) < plen or ftype != FRAME_TRAINING:
                continue
            try:
                d = msgpack.unpackb(payload, raw=False, strict_map_key=False)
            except Exception:
                continue
            if isinstance(d, dict):
                rows.append(d)
    return rows


def shown(frames, key, form, scale=1.0):
    """Mean of a field over the frames that hold it, or a dash."""
    width = int(form.split('.')[0])
    xs = [float(f[key]) for f in frames if key in f]
    return f"{scale * sum(xs) / len(xs):>{form}f}" if xs else f"{chr(0x2014):>{width}}"


def report(path):
    print(f"\n=== {path} ===")
    rows = parse(path)
    if not rows:
        print("  no training frames")
        return

    have = sum(1 for r in rows if 'snn_rate_med' in r)
    if have == 0:
        print(f"  {len(rows)} frames, but NO substrate telemetry.")
        print("  Run predates train_baby 0.8.3 / snn_controller 0.5.3.")
        return

    # Look at the window sizes BEFORE filtering on them -- otherwise the script
    # throws the data away and you cannot see why.
    wins = sorted(int(r.get('snn_rate_window', -1)) for r in rows if 'snn_rate_med' in r)
    uniq = sorted(set(wins))
    print(f"  counting window (snn_rate_window): min {wins[0]} / max {wins[-1]} "
          f"/ {len(uniq)} distinct values")
    print(f"    most common: " + " ".join(
        f"{v}x{wins.count(v)}" for v in sorted(uniq, key=lambda v: -wins.count(v))[:6]))
    sample = next((r for r in rows if 'snn_rate_med' in r), None)
    if sample:
        print("    sample frame: " + " ".join(
            f"{k}={sample[k]}" for k in sorted(sample) if k.startswith('snn_')))

    min_window = MIN_WINDOW
    if '--min-window' in sys.argv:
        min_window = int(sys.argv[sys.argv.index('--min-window') + 1])

    # Drop frames whose counting window is too short -- their rates are noise
    usable = [r for r in rows
              if r.get('snn_rate_window', 0) >= min_window and 'snn_rate_med' in r]
    print(f"  frames total          : {len(rows)}")
    print(f"  with telemetry        : {have}")
    print(f"  of those window >= {min_window}: {len(usable)}")
    if not usable:
        print(f"  No frame reaches a window of {min_window}. Largest seen: {wins[-1]}.")
        print("  Lower it with --min-window <n>. If the largest window is well below")
        print("  SNNConfig.homeostatic_interval, the reset happens more often than the")
        print("  configured interval -- worth checking before reading the rates.")
        return

    steps = [int(r.get('step', i)) for i, r in enumerate(usable)]
    print(f"  steps                 : {steps[0]} .. {steps[-1]}")

    print(f"\n  Over time ({BUCKETS} segments, target rate {TARGET}):")
    print(f"  {'step':>10} {'rate avg':>9} {'silent %':>8} {'thr p10':>8} "
          f"{'thr p90':>8} {'#upd':>6} {'err avg':>9} {'adapt avg':>10} {'adapt max':>10}")
    size = max(1, len(usable) // BUCKETS)
    for b in range(0, len(usable), size):
        chunk = usable[b:b + size]
        if not chunk:
            continue
        print(f"  {int(chunk[-1].get('step', 0)):>10}"
              + ''.join(' ' + shown(chunk, *c) for c in (
                  ('snn_rate_mean', '9.4'), ('snn_silent_frac', '8.1', 100), ('snn_thr_p10', '8.3'),
                  ('snn_thr_p90', '8.3'), ('snn_homeo_n', '6.0'), ('snn_err_mean', '9.4'),
                  ('snn_adapt_mean', '10.6'), ('snn_adapt_max', '10.6'))))

    # The decisive check: does the observed threshold change match what the
    # homeostatic controller reports it applied? If the controller applied
    # nothing and the thresholds moved anyway, something else writes to them.
    full = [r for r in usable if 'snn_homeo_n' in r and 'snn_thr_p90' in r]
    n0, n1, p90_0, p90_1 = [float(f[k]) for k in ('snn_homeo_n', 'snn_thr_p90')
                            for f in (full[0], full[-1])] if full else (0, 0, 0, 0)
    logged = [abs(float(r['snn_adapt_max'])) for r in usable if 'snn_adapt_max' in r]
    adapt_max = max(logged) if logged else None
    dn = n1 - n0
    if adapt_max is None or not full:
        print("\n  CROSS-CHECK: not possible, the log lacks snn_adapt_max, snn_homeo_n or snn_thr_p90.")
    elif dn > 0:
        print(f"\n  CROSS-CHECK:")
        print(f"    homeostatic updates in the run: {dn:.0f}")
        print(f"    largest adjustment it applied : {adapt_max:.6f}")
        print(f"    thr p90 {p90_0:.3f} -> {p90_1:.3f}  = {p90_1-p90_0:+.3f}")
        print(f"    per update                    : {(p90_1-p90_0)/dn:+.6f}")
        print(f"    maximum per the rule (0.01*0.95): 0.009500")
        if adapt_max < 1e-9 and abs(p90_1 - p90_0) > 0.01:
            print("    >> The homeostasis applied NOTHING (adapt = 0 throughout) and the")
            print("       thresholds moved anyway. Something else writes to them.")
            print("       Known writers besides _homeostatic_update:")
            print("         src/brain/snn_builder.py       - per-population init values")
            print("         src/brain/cerebellar_learning.py - granule cell thresholds")
            print("       Note that _homeostatic_update zeroes the adjustment for")
            print("       Izhikevich neurons, and on the Bittle every population is")
            print("       Izhikevich -- so the rate homeostasis is inert by construction.")
        elif adapt_max < 1e-9:
            print("    >> The homeostasis applied NOTHING (adapt = 0 throughout), and the")
            print("       thresholds stayed where they were. It does not regulate this run.")
        elif abs((p90_1 - p90_0) / dn) > 0.0095:
            print("    >> The threshold moves FASTER than the rule allows. Either")
            print("       something else writes to it, or the interval is shorter than")
            print("       assumed. Compare snn_homeo_n against the step count to get")
            print("       the actual interval.")
        else:
            print("    >> Within the rule, and the controller did apply adjustments.")

    first, last = usable[0], usable[-1]
    r0, r1 = float(first['snn_rate_med']), float(last['snn_rate_med'])

    print("\n  Reading:")
    print(f"    rate  {r0:.4f} -> {r1:.4f}   (target {TARGET})")
    print(f"    threshold median {shown([first], 'snn_thr_med', '0.3')} -> {shown([last], 'snn_thr_med', '0.3')}")
    print(f"    silent at the end: {shown([last], 'snn_silent_frac', '0.1', 100)} %")
    uq = float(last.get('snn_thr_uniq', 0))
    if uq and uq < 20:
        print(f"    NOTE: only {uq:.0f} distinct threshold values. With so few clusters")
        print("    the median jumps between them and is NOT a usable trend measure --")
        print("    read p10/p90, not p50.")
    if r1 < TARGET * 0.5:
        print("    >> The network ends below half its target rate.")
        if adapt_max is not None and adapt_max < 1e-9:
            print("       The homeostasis does not correct this: it applied nothing.")
        else:
            print("       Whether homeostasis is the cause is decided by the p10/p90")
            print("       trend, not by p50.")
    elif abs(r1 - TARGET) < TARGET * 0.5:
        if adapt_max is None:
            print("    >> Rate close to target. The log does not say whether homeostasis did it.")
        elif adapt_max < 1e-9:
            print("    >> Rate close to target, but not by homeostasis: it applied nothing.")
        else:
            print("    >> Rate close to target, and homeostasis applied adjustments.")
    else:
        print("    >> No clear picture.")


def main():
    # Keep flags out of the file list -- otherwise '--min-window' ends up as a
    # path in parse() and the script dies after the last report.
    args = sys.argv[1:]
    paths = []
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a == '--min-window':
            skip = True
            continue
        if a.startswith('--'):
            continue
        paths.append(a)
    if not paths:
        sys.exit(__doc__)
    for p in paths:
        report(p)


if __name__ == '__main__':
    main()
