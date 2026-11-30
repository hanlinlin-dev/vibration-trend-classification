"""Vibration Trend Classification and Onset Estimation.

Reads each .in file (a JSON line with "timestamps" and "values") from
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} as a JSON
line to the matching .out file in MAKEFUN_OUTPUT_DIR.

Method, in brief:
  1. Split off the sensor's low "floor" readings logged while the machine
     is inactive (a tight low cluster chained from the minimum value).
     The remaining readings are the active ones.
  2. Apply the brief's insufficient-data rules A and B on the active
     readings (count and time span).
  3. On log values, look for a temporary elevation that recovers
     (spike_recovery), then for a persistent upward departure
     (step_stable if the new level holds, sustained_rise if it keeps
     climbing).  Departures that cannot meet the brief's confirmation
     counts/spans, including a short elevated tail (rule C), are
     insufficient_data; anything else is no_change.
Pure standard library, deterministic, fast enough for 30000 readings.
"""

import json
import math
import os
import sys
from bisect import insort

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def split_floor(values):
    """Return the floor cutoff (values <= cutoff are inactive readings),
    or None when the series shows no distinct floor cluster."""
    sv = sorted(values)
    if len(sv) < 8:
        return None
    cap = sv[0] * 3.0
    top = sv[0]
    i = 1
    while i < len(sv) and sv[i] <= top * 1.8 and sv[i] <= cap:
        top = sv[i]
        i += 1
    rest = sv[i:]
    if len(rest) < 5:
        return None
    if top <= 0.45 * median(rest):
        return top
    return None


def rolling_median(xs, w=5):
    """Centered rolling median, window w (shrinks at the edges)."""
    n = len(xs)
    half = w // 2
    out = []
    win = []
    for i in range(n):
        lo = i - half
        hi = i + half
        # rebuild is O(w) per step via insort on a small window list
        win = sorted(xs[max(0, lo):min(n, hi + 1)])
        out.append(win[len(win) // 2])
    return out


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None

    cutoff = split_floor(v)
    if cutoff is None:
        act = list(zip(t, v))
    else:
        act = [(a, b) for a, b in zip(t, v) if b > cutoff]
    na = len(act)

    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    ta = [a for a, _ in act]
    va = [b for _, b in act]
    # Rule B: active readings span less than 14 days.
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    y = [math.log(b) for b in va]
    sm = rolling_median(y, 5)

    # Noise scale from residuals around the rolling median.
    res = sorted(abs(a - b) for a, b in zip(y, sm))
    sigma = 1.4826 * res[len(res) // 2] if res else 0.0

    # Bin the active series by index for level scans.
    B = min(100, na)
    bounds = [round(i * na / B) for i in range(B + 1)]
    lev = []
    for j in range(B):
        seg = y[bounds[j]:bounds[j + 1]]
        lev.append(median(seg) if seg else y[min(bounds[j], na - 1)])
    # Prefix sums of bin levels and of raw counts for O(1) range means.
    lev_pre = [0.0]
    for x in lev:
        lev_pre.append(lev_pre[-1] + x)
    cnt_pre = bounds[:]  # bounds[j] = raw readings before bin j

    def range_mean(a, b):
        if b <= a:
            return None
        return (lev_pre[b] - lev_pre[a]) / (b - a)

    def pre_stats(k):
        """(count, span) of active readings with index < k."""
        if k <= 0:
            return 0, 0.0
        return k, ta[k - 1] - ta[0]

    def post_stats(k):
        if k >= na:
            return 0, 0.0
        return na - k, ta[-1] - ta[k]

    def confirmable(k):
        pc, ps = pre_stats(k)
        qc, qs = post_stats(k)
        return pc >= 6 and ps >= 10.0 and qc >= 7 and qs >= 14.0

    # ---- spike_recovery: an elevated stretch that returns to baseline ----
    spike_delta = max(0.30, 3.0 * sigma)
    best_bump = None  # (delta, j1, j2)
    for j1 in range(B):
        base = range_mean(0, j1) if j1 >= 2 else None
        if base is None:
            continue
        for j2 in range(j1 + 1, min(B, j1 + 45) + 1):
            r1, r2 = bounds[j1], bounds[j2]
            if r2 - r1 < 2 or ta[r2 - 1] - ta[r1] < 1.0:
                continue  # a glitch-width bump is not a spike
            inside = range_mean(j1, j2)
            after = range_mean(j2, B) if B - j2 >= 2 else None
            if inside is None or after is None:
                continue
            d_in = inside - base
            if d_in < spike_delta:
                continue
            if after - base > 0.35 * d_in:
                continue  # did not recover toward the old baseline
            if inside - after < 0.6 * d_in:
                continue
            if best_bump is None or d_in > best_bump[0]:
                best_bump = (d_in, j1, j2)
    if best_bump is not None:
        d_in, j1, j2 = best_bump
        k = bounds[j1]  # first raw index of the bump
        base = median(y[:k]) if k >= 3 else None
        if base is not None:
            thr = base + 0.35 * d_in
            while k > 0 and sm[k - 1] > thr:
                k -= 1
            bump_end = bounds[j2] if j2 < B else na
            # The bump itself: at least 2 readings over at least a day.
            if bump_end - k >= 2 and ta[bump_end - 1] - ta[k] >= 1.0:
                # A decaying elevation that starts right after an
                # inactive gap is a restart transient, not a spike.
                transient = False
                if k > 0 and ta[k] - ta[k - 1] >= 3.0 and bump_end - k >= 3:
                    h = (bump_end - k) // 2
                    if median(y[k:k + h]) > median(y[k + h:bump_end]) + 0.10:
                        transient = True
                pc, ps = pre_stats(k)
                qc, qs = post_stats(k)
                if not transient and pc >= 6 and ps >= 10.0 \
                        and qc >= 7 and qs >= 14.0:
                    onset = 0.5 * (ta[k - 1] + ta[k]) if k > 0 else ta[0]
                    return "spike_recovery", onset
        # Unconfirmable bump: a temporary effect; fall through.

    # ---- persistent departure: upward level/trend change ----------------
    best = None  # (effect, k) of the strongest upward split
    for j in range(1, B):
        k = bounds[j]
        pc, _ = pre_stats(k)
        qc, _ = post_stats(k)
        if pc < 6 or qc < 2:
            continue
        pre_m = range_mean(0, j)
        post_m = range_mean(j, B)
        if pre_m is None or post_m is None:
            continue
        eff = post_m - pre_m
        if best is None or eff > best[0]:
            best = (eff, k)
    e_min = max(0.15, 2.2 * sigma)
    if best is not None and best[0] > e_min:
        eff, k = best
        pre_med = median(y[:k])
        post_last = median(y[max(k, na - max(3, na // 6)):])
        rise_like = post_last - median(y[k:k + max(3, (na - k) // 4)]) \
            if na - k >= 4 else 0.0
        # A slow or two-stage rise fools rise_like (the argmax split sits
        # late, inside the climb): rescue it with the transition width.
        # Only for a large climb, where fraction-of-climb crossings are
        # safely above the baseline noise band.
        if rise_like < 0.30:
            base_g = median(lev[:max(3, B // 5)])
            final_g = median(lev[-max(3, B // 6):])
            climb_g = final_g - base_g
            if climb_g >= 0.5:
                tb = [median(ta[bounds[j]:bounds[j + 1]])
                      if bounds[j + 1] > bounds[j] else ta[min(bounds[j], na - 1)]
                      for j in range(B)]
                j25 = j75 = None
                for j in range(B):
                    if j25 is None and lev[j] >= base_g + 0.25 * climb_g:
                        j25 = j
                    if lev[j] >= base_g + 0.75 * climb_g:
                        j75 = j
                        break
                if j25 is not None and j75 is not None and \
                        (tb[j75] - tb[j25]) >= 0.09 * (ta[-1] - ta[0]):
                    rise_like = 0.30  # wide transition: it is a rise
        # Refine the onset at reading level around the bin split.
        if rise_like >= 0.30:
            # A rise leaves the baseline gradually: take the first index
            # whose forward median clears a small share of the total rise.
            delta = max(0.08, 0.07 * (post_last - pre_med))
            kk = k
            for cand in range(max(3, k - 25), min(na - 3, k + 10)):
                if median(y[cand:cand + 5]) > pre_med + delta:
                    kk = cand
                    break
            k = kk
        else:
            # A step is a sharp edge: maximise the local level contrast.
            kk, best_c = k, None
            for cand in range(max(5, k - 20), min(na - 5, k + 10) + 1):
                c = median(y[cand:cand + 5]) - median(y[cand - 5:cand])
                if best_c is None or c > best_c:
                    best_c, kk = c, cand
            k = kk
        if confirmable(k):
            onset = 0.5 * (ta[k - 1] + ta[k]) if k > 0 else ta[0]
            if rise_like >= 0.30:
                return "sustained_rise", onset
            return "step_stable", onset
        # Unconfirmable departure.
        pc, ps = pre_stats(k)
        if pc >= 6 and ps >= 10.0:
            # A real-looking departure we cannot confirm: a short tail
            # (rule C) or the ambiguous span/count zone -> insufficient.
            return "insufficient_data", None
        # Departure too close to the start: treat as a transient.
        return "no_change", None

    # ---- rule C: a short elevated tail on an otherwise flat series ------
    if na >= 17:
        for m in range(2, 6):
            tail = y[na - m:]
            head = y[:na - m]
            if len(head) < 10:
                break
            hm = median(head)
            if min(tail) > hm + max(0.30, 3.0 * sigma):
                mid = 0.5 * (ta[na - m - 1] + ta[na - m])
                if ta[-1] - mid < 7.0:
                    return "insufficient_data", None
    return "no_change", None


def solve_one(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label in CHANGE_LABELS:
        onset = round(float(onset), 4)
        lo, hi = t[0], t[-1]
        onset = min(max(onset, lo), hi)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    targets = []
    if len(argv) > 1 and os.path.isfile(argv[1]):
        targets.append(argv[1])
    elif os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                targets.append(os.path.join(in_dir, name))
    if targets:
        os.makedirs(out_dir, exist_ok=True)
    for path in targets:
        ans = solve_one(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
