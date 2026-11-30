#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every ``.in`` file in ``MAKEFUN_INPUT_DIR`` (default ``/input``).  Each
file holds one JSON object with ``timestamps`` (elapsed days, strictly
increasing) and ``values`` (positive amplitudes).  For each input a ``.out``
file with the same stem is written to ``MAKEFUN_OUTPUT_DIR`` (default
``/output``) holding one JSON object with exactly the keys ``label`` and
``onset_time``.

Labels: ``sustained_rise``, ``step_stable``, ``spike_recovery``,
``no_change`` and ``insufficient_data``.  Pure standard library, fully
deterministic: the same input always produces byte-identical output.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

# A change counts as confirmed only with enough active readings on both
# sides of it; these are the gates from the task rules.
MIN_ACTIVE = 15          # rule A: fewer active readings than this
MIN_SPAN = 14.0          # rule B: active span shorter than this (days)
PRE_COUNT = 6            # readings strictly before a confirmed onset
PRE_SPAN = 10.0          # their span (days)
POST_COUNT = 7           # readings at or after a confirmed onset
POST_SPAN = 14.0         # their span (days)

GAIN_MIN = 0.10          # smallest log-level shift treated as a departure
SPIKE_MIN = 0.25         # smallest log elevation treated as a spike


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def remove_floor(ts, vs):
    """Drop low inactive (floor) readings.

    Floor readings form a tight low cluster when the values are sorted:
    growing from the minimum, consecutive values stay within a small ratio
    of each other and of the minimum.  The cluster only counts as a floor
    when its top sits far below the median of everything above it.
    """
    order = sorted(range(len(vs)), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    k = 1
    while k < len(sv) and sv[k] <= sv[k - 1] * 1.8 and sv[k] <= sv[0] * 3.0:
        k += 1
    if 0 < k < len(sv) and sv[k - 1] <= 0.45 * median(sv[k:]):
        floor = set(order[:k])
        ats = [t for i, t in enumerate(ts) if i not in floor]
        avs = [v for i, v in enumerate(vs) if i not in floor]
        if ats:
            return ats, avs
    return list(ts), list(vs)


class Bin(object):
    __slots__ = ("v", "t", "n", "t0", "t1", "i0", "i1")

    def __init__(self, v, t, n, t0, t1, i0, i1):
        self.v = v          # median log value
        self.t = t          # median time
        self.n = n          # reading count
        self.t0 = t0        # first time
        self.t1 = t1        # last time
        self.i0 = i0        # first active index
        self.i1 = i1        # last active index


def make_bins(ts, lv, target=100):
    """Group the active series into about ``target`` index bins."""
    n = len(ts)
    size = max(1, int(math.ceil(n / float(target))))
    bins = []
    i = 0
    while i < n:
        j = min(n, i + size)
        bins.append(Bin(median(lv[i:j]), median(ts[i:j]), j - i,
                        ts[i], ts[j - 1], i, j - 1))
        i = j
    return bins


def forward_median(lv, i, k=5):
    return median(lv[i:i + k])


def crossing_onset(ts, lv, start, level):
    """Onset where the forward median first reaches ``level``.

    Returns the midpoint of the two active readings bracketing the
    crossing, or None when the level is never reached.
    """
    for i in range(start, len(lv)):
        if forward_median(lv, i) >= level:
            if i == 0:
                return ts[0]
            return 0.5 * (ts[i - 1] + ts[i])
    return None


def step_onset(ts, lv, guess_i, pre_level, post_level):
    """Refine a step onset by local level contrast around the guess."""
    n = len(lv)
    k = 5
    best_i, best_score = None, None
    lo = max(k, guess_i - 12)
    hi = min(n - k, guess_i + 12)
    for i in range(lo, hi + 1):
        score = mean(lv[i:i + k]) - mean(lv[i - k:i])
        if best_score is None or score > best_score:
            best_i, best_score = i, score
    if best_i is None:
        best_i = min(max(guess_i, 1), n - 1)
    return 0.5 * (ts[best_i - 1] + ts[best_i])


def smooth(lv, half=2):
    """Centered median filter; removes single-reading dips and glitches."""
    out = []
    for i in range(len(lv)):
        out.append(median(lv[max(0, i - half):i + half + 1]))
    return out


def detect_spike(ts, lv, bins):
    """Look for a genuine elevation that peaks and then recovers.

    Works on a median-smoothed copy of the series so single low readings
    inside the elevation do not break it up.  Returns (onset, a, b) with
    the elevated run's active-index range, or None.  A decaying bump that
    starts right after a long inactive gap is a restart transient, not a
    spike.
    """
    n = len(lv)
    slv = smooth(lv)
    peak = max(range(n), key=lambda i: slv[i])
    pre = slv[max(0, peak - 30):max(1, peak - 3)]
    if len(pre) < 3:
        return None
    base = median(pre)
    gain = slv[peak] - base
    if gain < SPIKE_MIN:
        return None
    level = base + 0.45 * gain
    # Elevated run around the peak, tolerating single-reading dips.
    a = peak
    while a > 0:
        if slv[a - 1] >= level:
            a -= 1
        elif a > 1 and slv[a - 2] >= level:
            a -= 2
        else:
            break
    b = peak
    while b + 1 < n:
        if slv[b + 1] >= level:
            b += 1
        elif b + 2 < n and slv[b + 2] >= level:
            b += 2
        else:
            break
    if b - a + 1 < 2 or ts[b] - ts[a] < 1.0:
        return None
    # Recovery: a substantial tail of readings after the run must settle
    # back toward the base level and stay there.  A plateau wiggle on top
    # of a step fails this: too few readings follow it, or they stay high.
    after = slv[b + 1:]
    if len(after) < max(5, int(0.15 * n)):
        return None
    if median(after) > base + 0.45 * gain:
        return None
    if ts[-1] - ts[b + 1] < 2.0 and len(after) < 20:
        return None
    # Restart transient: the elevation starts just after a >= 3 day gap
    # and decays monotonically from its first reading.
    if a > 0 and ts[a] - ts[a - 1] >= 3.0:
        seg = slv[a:b + 1]
        if all(seg[i + 1] <= seg[i] + 1e-9 for i in range(len(seg) - 1)):
            return None
    onset = ts[a] if a == 0 else 0.5 * (ts[a - 1] + ts[a])
    return onset, a, b


def rule_c_tail(ts, lv):
    """Rule C: a clear upward departure only at the very end of the data.

    Two to five elevated active readings at the tail, too recent to judge:
    the span from the midpoint before the departure to the last reading is
    under seven days.
    """
    base = median(lv[:-5]) if len(lv) > 5 else median(lv)
    for j in (5, 4, 3, 2):
        if len(lv) - j < 3:
            continue
        tail = lv[len(lv) - j:]
        if min(tail) < base + GAIN_MIN:
            continue
        pre_t = ts[len(ts) - j - 1]
        first_t = ts[len(ts) - j]
        if ts[-1] - 0.5 * (pre_t + first_t) < 7.0:
            return True
    return False


def classify(ts, vs):
    ats, avs = remove_floor(ts, vs)
    if len(ats) < MIN_ACTIVE:
        return "insufficient_data", None
    if ats[-1] - ats[0] < MIN_SPAN:
        return "insufficient_data", None
    lv = [math.log(v) for v in avs]
    bins = make_bins(ats, lv)
    if len(bins) < 6:
        return "no_change", None

    spike = detect_spike(ats, lv, bins)
    if spike is not None:
        onset = spike[0]
        post = [t for t in ats if t >= onset]
        if len(post) >= 2:
            return "spike_recovery", onset

    # Strongest upward split of the bin levels.
    best_s, best_gain = None, 0.0
    for s in range(2, len(bins) - 1):
        gain = mean([b.v for b in bins[s:]]) - mean([b.v for b in bins[:s]])
        if gain > best_gain:
            best_s, best_gain = s, gain
    if best_s is None or best_gain < GAIN_MIN:
        if rule_c_tail(ats, lv):
            return "insufficient_data", None
        return "no_change", None

    pre_bins = bins[:best_s]
    post_bins = bins[best_s:]
    pre_level = mean([b.v for b in pre_bins])
    post_level = mean([b.v for b in post_bins])

    # Step or rise?  A rise keeps climbing after the split, or crosses its
    # levels over a wide share of the span (slow and two-stage rises).
    post_climb = mean([b.v for b in post_bins[-3:]]) - \
        mean([b.v for b in post_bins[:3]])
    is_rise = post_climb >= 0.45 * best_gain
    if not is_rise and best_gain >= 0.5:
        lo = crossing_onset(ats, lv, pre_bins[-1].i1,
                            pre_level + 0.2 * best_gain)
        hi = crossing_onset(ats, lv, pre_bins[-1].i1,
                            pre_level + 0.8 * best_gain)
        if lo is not None and hi is not None:
            width = (hi - lo) / max(ats[-1] - ats[0], 1e-9)
            if width >= 0.09:
                is_rise = True

    split_i = post_bins[0].i0
    if is_rise:
        onset = crossing_onset(
            ats, lv, max(0, split_i - len(ats) // 4),
            pre_level + max(0.05, 0.04 * best_gain))
        if onset is None:
            onset = ats[split_i]
    else:
        onset = step_onset(ats, lv, split_i, pre_level, post_level)

    # Confirmation gates.
    pre_ts = [t for t in ats if t < onset]
    post_ts = [t for t in ats if t >= onset]
    pre_ok = len(pre_ts) >= PRE_COUNT and \
        (not pre_ts or pre_ts[-1] - pre_ts[0] >= PRE_SPAN)
    post_ok = len(post_ts) >= POST_COUNT and \
        (not post_ts or post_ts[-1] - post_ts[0] >= POST_SPAN)
    if pre_ok and post_ok:
        return ("sustained_rise" if is_rise else "step_stable"), onset
    if len(pre_ts) >= PRE_COUNT:
        # A real-looking departure we cannot confirm yet.
        if rule_c_tail(ats, lv):
            return "insufficient_data", None
        return "insufficient_data", None
    return "no_change", None


def solve(ts, vs):
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = round(min(max(onset, ts[0]), ts[-1]), 4)
    return {"label": label, "onset_time": onset}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read().strip().splitlines()[0])
        result = solve(data["timestamps"], data["values"])
        out = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
