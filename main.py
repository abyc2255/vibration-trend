"""Vibration trend classification and onset estimation.

Reads one case from MAKEFUN_INPUT_DIR/<id>.in (JSON line with
"timestamps" and "values") and writes {"label", "onset_time"} as one
JSON line to MAKEFUN_OUTPUT_DIR/<id>.out.

Method (all in log10 amplitude space, where the generator's noise is
roughly multiplicative):
  1. Drop low "inactive floor" readings: the floor is a tight cluster
     of very small values separated from the active level by a large
     multiplicative gap.
  2. Drop isolated sensor glitches (a reading that disagrees with both
     its neighbours).
  3. Apply the insufficient-data rules A (too few active readings) and
     B (active span under 14 days).
  4. Find the baseline (the low, stable level the series starts at),
     scan for a sustained upward departure, and classify its shape:
     still rising at the end -> sustained_rise; reaches a plateau and
     stays there -> step_stable; rises then recovers to the baseline
     -> spike_recovery; nothing -> no_change.
  5. A clear upward departure that only shows up in the last 2-5
     readings is rule C -> insufficient_data.
  6. Onset is the midpoint between the last baseline reading and the
     first clearly elevated reading.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables -------------------------------------------------------------
FLOOR_ABS_CAP = 0.17     # a floor cluster never reaches this high
FLOOR_MIN_GAP = 1.4      # floor/active split needs this ratio
FLOOR_MAX_SPREAD = 4.0   # floor cluster max/min
GLITCH_FACTOR = 2.5      # isolated reading this far from both sides
MIN_ACTIVE = 15          # rule A
MIN_SPAN_DAYS = 14.0     # rule B
MIN_PRE_COUNT = 6        # confirmed change: readings before onset
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7       # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0
STEP_MIN_DEX = 0.055      # ~13% sustained level shift
SPIKE_MIN_DEX = 0.20     # spike peak must clear the baseline by this
SPIKE_MIN_SPAN = 3.0     # spike elevation must last this many days
SPIKE_MIN_COUNT = 3
RECOVER_DEX = 0.15       # "back to baseline" tolerance
RECOVER_MIN_SPAN = 7.0
RECOVER_MIN_COUNT = 4
RISE_MIN_DEX = 0.10      # early-post vs late-post level gain
TAIL_MAX_COUNT = 5       # rule C tail size
TAIL_MAX_DAYS = 7.0      # rule C: onset-to-end under this
MAX_POINTS = 400         # bin down to this many points for the scan


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad_sigma(xs, centre):
    """Robust sigma (in dex) of log values around a centre."""
    devs = [abs(x - centre) for x in xs]
    m = median(devs)
    return 1.4826 * m if m > 0 else 0.0


def count_blocks(lower_set, ts, vs):
    """How many separate time blocks the lower readings form.

    Walk the readings in time order; each transition from a higher
    reading to a lower one starts a new block. Floor readings recur
    throughout a series (many blocks); a genuine low regime before a
    step, or a baseline around a spike, forms one or two blocks.
    """
    blocks = 0
    prev_lower = False
    for i in range(len(ts)):
        cur = i in lower_set
        if cur and not prev_lower:
            blocks += 1
        prev_lower = cur
    return blocks


def detect_floor(ts, vs):
    """Return a boolean mask: True where the reading is floor.

    The floor is the tight cluster of very small values at the bottom,
    separated from the active level by a large multiplicative gap.
    Two ways to accept a split: the lower side stays under
    FLOOR_ABS_CAP, or the gap is wide (>= 2x) and the lower readings
    recur in at least three separate time blocks (floor readings keep
    appearing all along the series; a pre-step regime or a baseline
    around a spike does not).
    """
    n = len(vs)
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    best = None  # (gap, split_index)
    for k in range(2, n):
        lo_max = sv[k - 1]
        if lo_max >= 0.5:
            break
        if sv[k - 1] <= 0:
            continue
        gap = sv[k] / sv[k - 1]
        spread = sv[k - 1] / sv[0]
        if gap < FLOOR_MIN_GAP:
            continue
        if lo_max < FLOOR_ABS_CAP:
            ok = spread <= FLOOR_MAX_SPREAD
        elif gap >= 2.0:
            # recurring floor: the block count is the evidence, so a
            # floor that drifted a long way may spread widely; with a
            # single isolated active reading the floor forms only two
            # blocks, which a huge gap and a very low level still prove
            lower = set(order[:k])
            ok = (spread <= 10.0
                  and (count_blocks(lower, ts, vs) >= 3
                       or (gap >= 4.0 and lo_max < 0.25
                           and count_blocks(lower, ts, vs) >= 2)))
        else:
            ok = False
        if ok and (best is None or gap > best[0]):
            best = (gap, k)
    if best is None:
        return [False] * n
    cut = best[1]
    floor_idx = set(order[:cut])
    return [i in floor_idx for i in range(n)]


def deglitch(ts, ys):
    """Drop isolated outliers: a reading far from both neighbours.

    ys are log10 values, time-ordered. Returns a keep mask.
    """
    n = len(ys)
    keep = [True] * n
    for i in range(n):
        prev = ys[max(0, i - 3):i]
        nxt = ys[i + 1:i + 4]
        if not prev and not nxt:
            continue
        bad = 0
        sides = 0
        if prev:
            sides += 1
            if abs(ys[i] - median(prev)) > math.log10(GLITCH_FACTOR):
                bad += 1
        if nxt:
            sides += 1
            if abs(ys[i] - median(nxt)) > math.log10(GLITCH_FACTOR):
                bad += 1
        # only drop it when BOTH sides disagree: a first or last
        # reading has no second side to corroborate it, and a genuine
        # tail departure sits exactly there
        if sides == 2 and bad == 2:
            keep[i] = False
    return keep


def bin_points(ts, ys):
    """Reduce to at most MAX_POINTS time-ordered (t, y, weight) points.

    Dense series are binned by time (median log value per bin); sparse
    series pass through unchanged.
    """
    n = len(ts)
    if n <= MAX_POINTS:
        return [(ts[i], ys[i], 1) for i in range(n)]
    span = ts[-1] - ts[0]
    nb = MAX_POINTS
    width = span / nb if span > 0 else 1.0
    bins = {}
    for i in range(n):
        b = min(nb - 1, int((ts[i] - ts[0]) / width))
        bins.setdefault(b, []).append(i)
    pts = []
    for b in sorted(bins):
        idx = bins[b]
        pts.append((median([ts[i] for i in idx]),
                    median([ys[i] for i in idx]),
                    len(idx)))
    return pts


def rolling_median(pts, win=5, trailing=False):
    """Rolling median of y over the points list.

    Centred by default; trailing=True uses only past points, which is
    what departure detection wants (a centred window sees the future
    and fires early on noise just before the real change).
    """
    m = len(pts)
    half = win // 2
    out = []
    for i in range(m):
        if trailing:
            lo = max(0, i - win + 1)
            hi = i + 1
        else:
            lo = max(0, i - half)
            hi = min(m, i + half + 1)
        out.append(median([pts[j][1] for j in range(lo, hi)]))
    return out


def classify(ts, vs):
    """Core classifier. ts/ vs are the raw input arrays."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None

    floor = detect_floor(ts, vs)
    at = [ts[i] for i in range(n) if not floor[i]]
    av = [vs[i] for i in range(n) if not floor[i]]

    # Rules A and B (glitches still count as active readings here).
    if len(at) < MIN_ACTIVE:
        return "insufficient_data", None
    if at[-1] - at[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    ay = [math.log10(v) for v in av]
    keep = deglitch(at, ay)
    dt = [at[i] for i in range(len(at)) if keep[i]]
    dy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(dt) < MIN_ACTIVE:
        return "insufficient_data", None

    pts = bin_points(dt, dy)
    m = len(pts)
    rm = rolling_median(pts, 5)

    # Rough baseline: a low percentile of the rolling medians. The
    # pre-change level is the lowest sustained level in the series.
    b0 = sorted(rm)[max(0, int(0.25 * m) - 1)] if m else dy[0]
    pre_noise = mad_sigma(dy[: max(6, len(dy) // 4)],
                          median(dy[: max(6, len(dy) // 4)]))
    thr = max(0.04, 1.5 * pre_noise)  # "clearly elevated" threshold

    # --- helper: sustained elevated runs in a rolling median --------
    def elevated_runs(level, series=None):
        s = rm if series is None else series
        runs = []
        i = 0
        while i < m:
            if s[i] > level:
                j = i
                while j + 1 < m and s[j + 1] > level:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        return runs

    # --- step / rise scan: split maximising post - pre level ---------
    # prefix sums of y (weighted) for O(1) split means
    wsum = [0.0]
    ysum = [0.0]
    for _, y, w in pts:
        wsum.append(wsum[-1] + w)
        ysum.append(ysum[-1] + y * w)

    def seg_mean(a, b):
        w = wsum[b] - wsum[a]
        return (ysum[b] - ysum[a]) / w if w > 0 else float("nan")

    best = None  # (d, split)
    for s in range(1, m):
        pre_n = wsum[s]
        post_n = wsum[m] - wsum[s]
        if pre_n < MIN_PRE_COUNT or post_n < MIN_POST_COUNT:
            continue
        if pts[s - 1][0] - pts[0][0] < MIN_PRE_SPAN - 1e-9:
            continue
        if pts[-1][0] - pts[s][0] < MIN_POST_SPAN - 1e-9:
            continue
        d = seg_mean(s, m) - seg_mean(0, s)
        if best is None or d > best[0]:
            best = (d, s)

    # pooled noise for a significance guard
    sig = mad_sigma(dy, median(dy))
    sig_thr = 4.0 * sig / math.sqrt(min(len(dy), 60)) if sig > 0 else 0.0
    change_d = best[0] if best else 0.0
    # A sharp local jump at the split separates a real step from a slow
    # drift: a drift's best split has almost no local jump. The window
    # spans two weekly cycles so a cycle averages out.
    local_jump = 0.0
    if best is not None:
        s_t = pts[best[1]][0]
        pre_l = [y for t, y in zip(dt, dy) if s_t - 14.0 <= t < s_t]
        post_l = [y for t, y in zip(dt, dy) if s_t <= t < s_t + 14.0]
        if len(pre_l) >= 3 and len(post_l) >= 3:
            local_jump = median(post_l) - median(pre_l)
        else:
            local_jump = change_d
    has_level_change = (
        change_d > max(STEP_MIN_DEX, sig_thr)
        and ((local_jump > max(0.35 * change_d, 0.035)
              and local_jump <= 1.8 * change_d)
             or change_d > 0.20)
    )
    # A tail elevation is not a confirmed change: the first quarter of
    # the post-split segment must already be elevated. If it is still
    # on the baseline, the "change" is only the last few readings and
    # rule C below decides it.
    if has_level_change and best is not None:
        s_t = pts[best[1]][0]
        post_span_s = pts[-1][0] - s_t
        first_post = [y for t, y, _ in pts
                      if s_t <= t <= s_t + 0.25 * post_span_s]
        if first_post and median(first_post) <= b0 + 0.03:
            has_level_change = False

    # --- spike scan ----------------------------------------------------
    # A short (3-point) rolling median: a 5-point window averages a
    # brief spike away. A lone glitch still cannot lift a 3-point
    # median (it needs 2 of 3 elevated).
    rm3 = rolling_median(pts, 3)
    spike = None  # (onset_index_in_pts, peak_dex, peak_index_in_pts)
    for (a, b) in elevated_runs(b0 + 0.12, rm3):
        # elevation duration measured by its bracket: the last baseline
        # reading before the run to the first one after it. The span
        # between the first and last elevated readings alone
        # understates it when sampling is sparse.
        span_lo = pts[a - 1][0] if a > 0 else pts[a][0]
        span_hi = pts[b + 1][0] if b + 1 < m else pts[b][0]
        span = span_hi - span_lo
        cnt = wsum[b + 1] - wsum[a]
        if span < SPIKE_MIN_SPAN or cnt < SPIKE_MIN_COUNT:
            continue
        peak_idx = a + rm3[a:b + 1].index(max(rm3[a:b + 1]))
        peak = rm3[peak_idx] - b0
        if peak < SPIKE_MIN_DEX:
            continue
        # a restart transient (brief elevation right after a long gap)
        # is not a spike
        gap_before = 0.0
        for j in range(len(dt) - 1):
            if dt[j] < pts[a][0] <= dt[j + 1]:
                gap_before = dt[j + 1] - dt[j]
                break
        if gap_before >= 5.0 and span < 7.0:
            continue
        # recovery after the peak: rolling median back near baseline
        rec = None
        for k in range(b + 1, m):
            if rm3[k] <= b0 + 0.12:
                rec = k
                break
        if rec is None:
            continue
        # recovery must be sustained to (near) the end
        tail = [rm3[k] for k in range(rec, m)]
        if not tail:
            continue
        rec_span = pts[-1][0] - pts[rec][0]
        rec_cnt = wsum[m] - wsum[rec]
        if rec_span < RECOVER_MIN_SPAN or rec_cnt < RECOVER_MIN_COUNT:
            continue
        if median(tail) > b0 + RECOVER_DEX:
            continue
        # baseline must be established before the elevation
        if wsum[a] < MIN_PRE_COUNT or pts[a][0] - pts[0][0] < MIN_PRE_SPAN - 1e-9:
            continue
        spike = (a, peak, peak_idx)
        break

    # --- first sustained departure from the baseline ------------------
    # Trailing rolling median: a centred window would see the future
    # and fire early on noise just before the real change.
    trm = rolling_median(pts, 5, trailing=True)

    def first_departure(must_reach=None):
        """Index of the first point starting a sustained elevated run.

        must_reach: the run must extend to (within 3 days of) this
        time. A restart transient or a cycle peak decays back to the
        baseline and never reaches the change the scan found, so it
        is skipped; the real departure runs on through the split.
        """
        i = 0
        while i < m:
            if trm[i] > b0 + thr:
                j = i
                while j + 1 < m and trm[j + 1] > b0 + thr:
                    j += 1
                if j - i + 1 >= 3 and pts[j][0] - pts[i][0] >= 4.0:
                    if must_reach is None or pts[j][0] >= must_reach - 3.0:
                        return i
                i = j + 1
            else:
                i += 1
        return None

    # --- onset refinement from raw readings ---------------------------
    def refine_onset(dep_idx):
        """Midpoint between last baseline and first elevated raw reading.

        The trailing-median run lags the true onset by a couple of
        readings, so the raw scan starts a few points before the run.
        For a gradual rise the first clearly elevated reading lags the
        true onset, so a line fitted to the early rise and extrapolated
        back to the baseline pulls the estimate earlier.
        """
        t_dep = pts[dep_idx][0]
        # scan back a few points, but no more than 10 days: in sparse
        # data six points can span far more than the departure lag.
        scan_from = max(pts[max(0, dep_idx - 6)][0], t_dep - 10.0)
        # first raw reading at/after the scan start that is elevated
        # with persistence (median of it + next four also elevated;
        # five readings average out a weekly cycle that would break
        # a three-reading check) and whose next two readings are
        # elevated too (a lone noise spike is not a departure)
        hi_i = None
        for i in range(len(dt)):
            if dt[i] < scan_from:
                continue
            nxt = dy[i:i + 5]
            nxt2 = dy[i + 1:i + 3]
            if (len(nxt) >= 2 and median(nxt) > b0 + thr * 0.5
                    and len(nxt2) >= 1
                    and median(nxt2) > b0 + thr * 0.5
                    and dy[i] > b0 + thr * 0.5):
                hi_i = i
                break
        if hi_i is None:
            return t_dep
        # last raw reading before hi_i that sits on the baseline
        lo_i = None
        for i in range(hi_i - 1, max(-1, hi_i - 12), -1):
            if abs(dy[i] - b0) <= max(0.10, 2.5 * pre_noise):
                lo_i = i
                break
        if lo_i is None:
            return dt[hi_i]
        onset = 0.5 * (dt[lo_i] + dt[hi_i])
        # line-fit refinement: extrapolate the early rise back to b0.
        # Only when the level keeps rising after hi (a jump to a flat
        # plateau, or a spike, must not be extrapolated). Fit in both
        # log space (an accelerating rise) and linear space (a linear
        # rise) and take the later crossing: the log fit of a linear
        # rise overshoots early, the linear fit of an accelerating
        # rise overshoots early too, so the later one is the safer
        # estimate; average it with the midpoint.
        rise_after = None
        w1 = [dy[i] for i in range(len(dt))
              if dt[hi_i] <= dt[i] < dt[hi_i] + 10.0]
        w2 = [dy[i] for i in range(len(dt))
              if dt[hi_i] + 10.0 <= dt[i] < dt[hi_i] + 20.0]
        if len(w1) >= 2 and len(w2) >= 2:
            rise_after = median(w2) - median(w1)
        if rise_after is not None and rise_after > 0.05:
            fit_i = [i for i in range(hi_i, len(dt))
                     if dt[i] <= dt[hi_i] + 15.0]
            if len(fit_i) >= 4:
                xs = [dt[i] for i in fit_i]
                crosses = []
                # log-space fit
                ys = [dy[i] for i in fit_i]
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                den = sum((x - mx) ** 2 for x in xs)
                if den > 0:
                    slope = sum((x - mx) * (y - my)
                                for x, y in zip(xs, ys)) / den
                    if slope > 0.003:
                        crosses.append((b0 - (my - slope * mx)) / slope)
                # linear-space fit
                ys_lin = [10 ** dy[i] for i in fit_i]
                my_lin = sum(ys_lin) / len(ys_lin)
                if den > 0:
                    slope_lin = sum((x - mx) * (y - my_lin)
                                    for x, y in zip(xs, ys_lin)) / den
                    if slope_lin > 0:
                        crosses.append(
                            (10 ** b0 - (my_lin - slope_lin * mx))
                            / slope_lin)
                good = [c for c in crosses
                        if dt[lo_i] - 4.0 <= c <= dt[hi_i]]
                if good:
                    onset = 0.5 * (onset + max(good))
        # the departure is within the scan-back window of the run
        # start; a cycle peak far before it is not the onset
        return min(max(onset, t_dep - 10.0), t_dep + 6.0)

    # --- spike branch ------------------------------------------------
    if spike is not None:
        dep = first_departure(must_reach=pts[spike[2]][0])
        onset = refine_onset(dep) if dep is not None else pts[spike[0]][0]
        # the spike's own run starts when its readings first lift the
        # median; a cycle peak just before it must not drag the onset
        # days earlier than the run
        onset = min(max(onset, pts[spike[0]][0] - 1.0),
                    pts[spike[0]][0] + 4.0)
        return "spike_recovery", onset

    if has_level_change:
        s = best[1]
        # NOTE: b0 stays the low baseline estimated up front. Estimating
        # it from the pre-split segment would swallow a gradual rise,
        # whose early part sits inside that segment.
        dep = first_departure(must_reach=pts[s][0])
        if dep is None:
            dep = s
        onset = refine_onset(dep)

        # shape: spike-like recovery? (late post back near baseline
        # while the middle peaked) -- checked first. The recovery must
        # be real: the last readings sit on the baseline and the peak
        # is not in the final quarter (a tail elevation is not a spike).
        post_span = pts[-1][0] - onset
        late = [y for t, y, _ in pts
                if t >= onset + 0.75 * post_span]
        mid_peak = max(rm[dep:]) if dep < m else b0
        peak_idx = dep + rm[dep:].index(mid_peak) if dep < m else dep
        last_raw = dy[-5:]
        if (late and median(late) <= b0 + RECOVER_DEX
                and mid_peak - b0 > SPIKE_MIN_DEX
                and post_span >= RECOVER_MIN_SPAN + SPIKE_MIN_SPAN
                and len(last_raw) >= 3
                and median(last_raw) <= b0 + RECOVER_DEX
                and pts[peak_idx][0] < onset + 0.7 * post_span):
            # verify the recovery tail is sustained, not a dip
            tail_span = pts[-1][0] - onset - 0.75 * post_span
            if tail_span >= RECOVER_MIN_SPAN:
                return "spike_recovery", onset

        # rise vs step: does the level keep climbing after onset?
        early = [y for t, y, _ in pts
                 if onset + 0.25 * post_span <= t
                 <= onset + 0.50 * post_span]
        late_y = late
        gain = None
        if early and late_y:
            gain = median(late_y) - median(early)
        # fitted log-slope over the post-onset period (skip transition)
        xs = [t for t, y, _ in pts
              if t >= onset + 0.20 * post_span]
        ys2 = [y for t, y, _ in pts
               if t >= onset + 0.20 * post_span]
        slope_gain = 0.0
        if len(xs) >= 4:
            mx = sum(xs) / len(xs)
            my = sum(ys2) / len(ys2)
            den = sum((x - mx) ** 2 for x in xs)
            if den > 0:
                slope = sum((x - mx) * (y - my)
                            for x, y in zip(xs, ys2)) / den
                slope_gain = slope * (xs[-1] - xs[0])
        if (gain is not None and gain > RISE_MIN_DEX) or slope_gain > 0.15:
            return "sustained_rise", onset
        # recurrence guard: post level seen before, then dropped away.
        # The earlier level must be clearly ABOVE the baseline (a
        # return to an earlier high regime); the baseline itself is
        # within 0.12 dex of a small step's post level, which is not
        # a recurrence.
        post_level = median(late_y) if late_y else seg_mean(s, m)
        # trailing median only: a centred window would see the step's
        # own future readings and fake an "earlier" high regime
        pre_trm = rolling_median(pts, 5, trailing=True)[:dep]
        for k in range(len(pre_trm)):
            if (abs(pre_trm[k] - post_level) <= 0.12
                    and pre_trm[k] > b0 + 0.20):
                # sustained at that level before onset?
                j = k
                while j + 1 < len(pre_trm) and \
                        abs(pre_trm[j + 1] - post_level) <= 0.12:
                    j += 1
                # the level must really have dropped away after the
                # earlier regime, for at least a few days, before the
                # current departure; and the regime must be more than
                # a couple of readings (two sparse readings can span
                # a long time without being a regime)
                dropped = any(pre_trm[q] <= b0 + 0.12
                              for q in range(j + 1, len(pre_trm)))
                if (j - k + 1 >= 3
                        and pts[j][0] - pts[k][0] >= 7.0
                        and dropped
                        and pts[dep][0] - pts[j][0] >= 7.0):
                    return "no_change", None
                break
        # A step's best split sits almost on the true onset, so pull a
        # stray refined onset back toward it.
        onset = min(max(onset, pts[s][0] - 2.5), pts[s][0] + 0.5)
        return "step_stable", onset

    # --- rule C: clear departure only in the last few readings --------
    # tail = trailing readings clearly above the baseline. Up to two
    # trailing readings that are not elevated (a cycle trough at the
    # very end) are skipped before counting the tail.
    end = len(dy)
    skipped = 0
    while end > 0 and dy[end - 1] <= b0 + 0.15 and skipped < 2:
        end -= 1
        skipped += 1
    tail_start = None
    for i in range(end - 1, -1, -1):
        if dy[i] > b0 + 0.15:
            tail_start = i
        else:
            break
    if tail_start is not None:
        tail = dy[tail_start:end]
        k = len(tail)
        if 2 <= k <= TAIL_MAX_COUNT:
            t_first = dt[tail_start]
            t_last = dt[-1]
            t_pre = dt[tail_start - 1] if tail_start > 0 else dt[0]
            mid = 0.5 * (t_pre + t_first)
            if t_last - mid < TAIL_MAX_DAYS:
                # a restart transient or a return to an earlier high
                # regime does not trigger C
                gap_before = (t_first - dt[tail_start - 1]
                              if tail_start > 0 else 0.0)
                transient = gap_before >= 5.0 and k <= 3
                decayed = dy[end - 1] <= b0 + 0.10
                if not transient and not decayed:
                    return "insufficient_data", None

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return 0
    for name in names:
        stem = name[:-3]
        try:
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, stem + ".out"))
        except Exception:
            with open(os.path.join(out_dir, stem + ".out"),
                      "w", encoding="utf-8") as f:
                f.write(json.dumps({"label": "insufficient_data",
                                    "onset_time": None}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
