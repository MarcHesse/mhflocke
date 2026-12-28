"""
What is the learning signal made of, and does it vary?

R-STDP changes a weight by learning rate * eligibility * modulator. The modulator is
built from the reward R and the prediction error PE, see SNNController.apply_rstdp.
This script reads both from the log:

  REWARD     how much R varies, whether that has structure over time, and whether it
             goes along with speed
  MODULATOR  what reaches the weight change after mixing, and after the baseline if on
  BRANCH     how often the prediction error takes part, and the share of R and PE in
             the size of the signal

Up to v0.8.4.3 it judged learning by R alone. That was wrong: with a constant reward the
modulator still varies through PE. The eligibility traces are not in the log, so this
script does not say whether the network can learn. Whether weights changed is reported.

Values of one learning call that appear in several log lines are counted once.

Usage:
    py -3.11 scripts/analyze_reward_gradient.py <flog> [<flog2> ...]
"""
import sys
import math
import struct

try:
    import msgpack
except ImportError:
    sys.exit("msgpack not installed")

FRAME_TRAINING = 0x02
SIM_DT = 0.002
BUCKETS = 10
MIN_FRAMES = 30       # below this, spread and correlations are numbers without a reading
PE_THRESHOLD = 0.05   # default of SNNConfig, used only for logs without snn_pe_threshold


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


def stats(v):
    n = len(v)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = sum(v) / n
    var = sum((x - m) ** 2 for x in v) / n
    return m, math.sqrt(var), min(v), max(v)


def corr(a, b):
    """Correlation, or None where it is not defined: a constant side, or under 3 pairs."""
    n = min(len(a), len(b))
    if n < 3:
        return None
    ma, mb = sum(a[:n]) / n, sum(b[:n]) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    da = math.sqrt(sum((a[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((b[i] - mb) ** 2 for i in range(n)))
    return num / (da * db) if da > 1e-12 and db > 1e-12 else None


def constant(v):
    """No spread worth the name: under 1 % of the mean, or none at all where the mean is 0."""
    m, sd, _, _ = stats(v)
    return sd <= max(0.01 * abs(m), 1e-12)


def signed(x):
    return "not defined" if x is None else f"{x:+.4f}"


def report(path):
    print(f"\n=== {path} ===")
    rows = parse(path)
    key = 'learning_signal'
    have = [r for r in rows if key in r]
    if not have:
        print(f"  '{key}' missing from the FLOG -- check the field name.")
        avail = sorted({k for r in rows[:50] for k in r})
        print("  fields present:", ", ".join(avail[:40]))
        return

    R = [float(r[key]) for r in have]
    steps = [int(r.get('step', i)) for i, r in enumerate(have)]
    m, sd, lo, hi = stats(R)

    print(f"  frames with reward    : {len(R)}  (steps {steps[0]}..{steps[-1]})")
    print(f"  R  mean / sd          : {m:.6f} / {sd:.6f}")
    print(f"  R  min / max / range  : {lo:.6f} / {hi:.6f} / {hi-lo:.6f}")
    rel = f"{sd / abs(m):.4f}   (sd / |mean|)" if abs(m) > 1e-12 else 'not defined, the mean is 0'
    print(f"  coefficient of variation: {rel}")

    # 2. Structure: lag-one autocorrelation
    ac = corr(R[:-1], R[1:])
    print(f"  autocorrelation lag-1 : {signed(ac)}")

    # 3. Coupling to speed
    v = []
    Rv = []
    if all('pos_x' in r and 'pos_y' in r for r in have[:5]):
        for i in range(1, len(have)):
            if 'pos_x' not in have[i] or 'pos_x' not in have[i-1]:
                continue
            d = math.hypot(float(have[i]['pos_x']) - float(have[i-1]['pos_x']),
                           float(have[i]['pos_y']) - float(have[i-1]['pos_y']))
            dt = (steps[i] - steps[i-1]) * SIM_DT
            if dt > 0:
                v.append(d / dt)
                Rv.append(R[i])
    if v:
        cv = corr(v, Rv)
        mv, sdv, _, _ = stats(v)
        print(f"  v mean / sd           : {mv:.4f} / {sdv:.4f} m/s")
        print(f"  corr(v, R)            : {signed(cv)}   <- does going faster pay?")
    else:
        cv = None

    # Over time: does the reward improve?
    print(f"\n  Over time ({BUCKETS} segments):")
    print(f"  {'step':>10} {'R mean':>10} {'R sd':>10}")
    size = max(1, len(R) // BUCKETS)
    for b in range(0, len(R), size):
        chunk = R[b:b + size]
        if not chunk:
            continue
        cm, csd, _, _ = stats(chunk)
        print(f"  {steps[min(b+size, len(R))-1]:>10} {cm:>10.6f} {csd:>10.6f}")

    # CONTROL: learning_signal is the RAW R going into apply_rstdp. The baseline
    # is subtracted inside it. What actually reaches dw is snn_modulator. Without
    # this comparison an A/B on the baseline says nothing about its effect.
    learned = distinct_calls(rows)
    mod = [float(r['snn_modulator']) for r in learned if 'snn_modulator' in r]
    ema = [float(r['snn_reward_ema']) for r in rows if 'snn_reward_ema' in r]
    on = next((int(r['snn_baseline_on']) for r in rows if 'snn_baseline_on' in r), None)
    if mod:
        mm, msd, mlo, mhi = stats(mod)
        pos = 100.0 * sum(1 for x in mod if x > 0) / len(mod)
        print(f"\n  MODULATOR (what actually reaches dw):")
        print(f"    baseline active     : {'YES' if on else 'no'}")
        print(f"    mean / sd           : {mm:+.6f} / {msd:.6f}")
        print(f"    min / max           : {mlo:+.6f} / {mhi:+.6f}")
        print(f"    share positive      : {pos:.1f} %   (the sign only; the mean is above)")
        if ema and on:             # without the baseline the expectation is never updated
            em, _, elo, ehi = stats(ema)
            print(f"    E[R] mean/min/max   : {em:.4f} / {elo:.4f} / {ehi:.4f}")
        if on and abs(mm) > 0.05:
            print("    >> Baseline is on, but the mean of the modulator is not near zero.")
        elif on and pos > 60:
            print("    >> Mean near zero, but mostly positive: a skewed distribution.")
    else:
        print("\n  snn_modulator missing from the FLOG -- run predates snn_controller 0.5.3.")

    # WHICH BRANCH shapes the learning signal? apply_rstdp uses (1-w)*R + w*(-PE)
    # above the PE threshold and R alone at or below it.
    calls = [int(r['snn_rstdp_calls']) for r in rows if 'snn_rstdp_calls' in r]
    hits = [int(r['snn_pe_branch_hits']) for r in rows if 'snn_pe_branch_hits' in r]
    if calls and hits:
        dc, dh = calls[-1], hits[-1]       # both count from the start of the run
        print(f"\n  LEARNING PATH BRANCH:")
        print(f"    apply_rstdp calls   : {dc}")
        print(f"    of those PE branch  : {dh}  ({100.0*dh/dc if dc else 0:.1f} %)")
        pe = [abs(float(r['snn_pe_in'])) for r in learned if 'snn_pe_in' in r]
        if pe:
            pm, psd, plo, phi = stats(pe)
            thr = next((float(r['snn_pe_threshold']) for r in rows if 'snn_pe_threshold' in r), PE_THRESHOLD)
            print(f"    |PE| mean/min/max   : {pm:.4f} / {plo:.4f} / {phi:.4f}  (threshold {thr:g})")
        # Do NOT hardcode the weighting -- it is settable via --pe-blend. A fixed
        # 0.1/0.9 reports the exact opposite of the truth at w=0.3.
        w = next((float(r['snn_pe_blend']) for r in rows if 'snn_pe_blend' in r), None)
        if w is None:
            w = 0.9
            print(f"    pe_blend            : not logged, assuming default {w}")
        else:
            print(f"    pe_blend            : {w:.2f}")
        shares = signal_shares(learned, w)
        if shares:
            share_r, share_pe, on, n = shares
            print(f"    learning calls read : {n} (each counted once), {on} in the PE branch")
            print(f"    share R             : {share_r:.1f} %")
            print(f"    share PE            : {share_pe:.1f} %")
            if share_pe > share_r:
                print("    >> The prediction error has the larger share in these calls.")
            else:
                print("    >> The reward has the larger share in these calls.")
        else:
            print("    share R and PE      : not defined, the learning signal is 0 or not logged")
        if dc and dh == 0:
            print("    >> The PE branch never fired. The learning signal was the reward alone.")
        elif dc and dh / dc > 0.9:
            print(f"    >> The PE branch is taken in {100.0*dh/dc:.1f} % of the calls. The threshold")
            print("       separates little.")
        elif dc:
            print("    >> Both branches occur.")

    print("\n  Reading:")
    if len(R) < MIN_FRAMES:
        print(f"    >> Only {len(R)} logged frames: too few to judge spread, structure or")
        print("       coupling. Run with a smaller --log-every, for example 7.")
        return
    # The reward alone does not decide whether R-STDP has something to work with.
    # dw = learning rate * eligibility * modulator, so the modulator is judged here.
    if constant(R):
        print("    >> The reward is practically constant. It gives learning no direction")
        print("       of its own.")
    elif ac is not None and abs(ac) < 0.05:
        print("    >> The reward varies from frame to frame without structure")
        print("       (autocorrelation ~0).")
    else:
        print("    >> The reward varies, with structure over time.")
    if len(mod) < MIN_FRAMES:
        print("    >> The modulator is logged for too few learning calls to judge it.")
    elif constant(mod):
        print("    >> The modulator is practically constant: every learning call scales the")
        print("       eligibility traces alike.")
    else:
        print("    >> The modulator varies, so the learning signal is not constant.")
    crc = [r['snn_weights_crc'] for r in rows if 'snn_weights_crc' in r]
    if len(crc) > 1:
        moved = sum(a != b for a, b in zip(crc, crc[1:]))
        print(f"    >> The weights of the SNN changed in {moved} of {len(crc) - 1} intervals between frames.")
    else:
        print("    >> Whether weights changed is not in this log.")
    print("    Not in the log: the eligibility traces. And none of this shows that the")
    print("    robot learned something useful; that takes a run with --freeze-weights.")
    if cv is not None and abs(cv) < 0.05:
        print("    >> corr(v, R) ~ 0: in this run going faster went without a better reward.")


def distinct_calls(frames):
    """One frame per learning call. Between two calls the log repeats the last values."""
    out, last = [], None
    for f in frames:
        call = f.get('snn_rstdp_calls')
        if call is None or call != last:
            out.append(f)
        last = call
    return out


def signal_shares(frames, default_blend=0.9):
    """Shares of reward and prediction error in the learning signal, in percent.

    Follows apply_rstdp step by step: above the threshold the signal is
    (1-w)*R + w*(-PE), at or below it R alone. Returns (share_r, share_pe,
    frames in the PE branch, frames), or None without the fields.
    """
    r_sum = pe_sum = 0.0
    hits = n = 0
    for f in frames:
        if 'snn_pe_in' not in f or 'snn_reward_in' not in f:
            continue
        pe, reward = float(f['snn_pe_in']), float(f['snn_reward_in'])
        w = float(f.get('snn_pe_blend', default_blend))
        n += 1
        if abs(pe) > float(f.get('snn_pe_threshold', PE_THRESHOLD)):
            hits += 1
            r_sum += abs((1.0 - w) * reward)
            pe_sum += abs(w * pe)
        else:
            r_sum += abs(reward)
    total = r_sum + pe_sum
    if not n or total <= 1e-12:
        return None
    return 100.0 * r_sum / total, 100.0 * pe_sum / total, hits, n


def main():
    paths = [a for a in sys.argv[1:] if not a.startswith('--')]
    if not paths:
        sys.exit(__doc__)
    for p in paths:
        report(p)


if __name__ == '__main__':
    main()
