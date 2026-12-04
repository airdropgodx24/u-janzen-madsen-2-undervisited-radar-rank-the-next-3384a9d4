"""Undervisited Radar: rank the next breakout games from a visit snapshot.

Reads a snapshot of game records (daily visits for the last 14 days,
total visits, favorites, average session length, age) and writes a
ranked list of at most 10 eligible games (under 25,000 visits) that are
likeliest to pass 100,000 visits within the next 30 days.

Method, per eligible game:
  * winsorise the daily series locally so a one-day spike cannot
    masquerade as growth, then fit a robust (Theil-Sen) log-growth
    slope, shrunk toward zero for short histories,
  * take the current daily level from the recent median, advanced by
    the fitted slope,
  * project 30 days forward with the growth rate decaying at a speed
    set by a quality score (favorites share and session length stand
    in for staying power),
  * penalise one-day spikes, spikes already fading inside the
    window, and old games,
  * keep only games whose projection plausibly clears 100,000.
Very young launches (one or two live days) get a separate, stricter
lane that only opens in strong weeks.

The whole snapshot also yields a platform drift estimate (how the
established games' recent week compares with the week before), which
says what kind of week it is and caps how many picks are made; in a
dead week only an overwhelming projection earns a pick, so the
answer is normally an empty list.

I/O: reads /input/<id>.in and writes /output/<id>.out when /input
exists; with two path arguments it reads and writes those; otherwise
it reads stdin and writes stdout.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_BAR = 100000
HORIZON = 30
MAX_PICKS = 10
PICK_BAR = 0.60          # projected total / 100k needed to be picked
DEAD_WEEK_BAR = 2.50     # much higher bar when the platform drifts down
YOUNG_BAR = 1.15         # bar for one/two-day launches
YOUNG_MAX = 2            # at most this many launches per snapshot
YOUNG_LEVEL = 700        # launch day visits needed for the young lane
YOUNG_Q = 0.55           # launch quality needed for the young lane
SHRINK_K = 3.0           # slope shrinkage: slope *= n / (n + SHRINK_K)
DECAY_A = 0.865          # growth decay per day at quality 0
DECAY_B = 0.10           # extra decay headroom at quality 1
FADE_MIN = 0.75          # recent level / recent peak below this = fading
CAP_QUIET = 4            # pick cap in a quiet week
CAP_NORMAL = 8           # pick cap in a normal week
TREND_CAP = 2.5          # level may exceed the early trend by at most this
SHORT_FACTOR = 0.9       # score factor for 3-4 day histories
SPIKE_THRESH = 0.28      # max-day share of the window above this = spiky
SPIKE_RATE = 2.5         # spike penalty steepness
AGE_THRESH = 45          # games older than this are penalised
AGE_RATE = 0.011         # age penalty per extra day
WEEK_EXP = 0.5           # platform drift exponent for the week multiplier
Q_FAV_W = 0.5            # quality weight on favorites share


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def live_series(daily):
    """Daily visits from the first nonzero day on (leading zeros are
    pre-release days for young games)."""
    start = 0
    while start < len(daily) and daily[start] <= 0:
        start += 1
    return daily[start:]


def winsorise(live):
    """Cap each day at twice the median of its neighbours (three on
    each side). A steady ramp is untouched; a one-day spike is cut
    down to the neighbourhood's scale."""
    n = len(live)
    out = []
    for t in range(n):
        neigh = live[max(0, t - 3):t] + live[t + 1:t + 4]
        if neigh:
            cap = 2.0 * median(neigh)
            out.append(min(live[t], cap) if cap > 0 else live[t])
        else:
            out.append(live[t])
    return out


def theil_sen(series):
    """Theil-Sen fit of log1p(daily): median pairwise slope and the
    matching intercept. Robust to a stray spike day."""
    n = len(series)
    if n < 2:
        return 0.0, math.log1p(series[0]) if series else 0.0
    ys = [math.log1p(v) for v in series]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    slope = median(slopes)
    intercept = median([ys[i] - slope * i for i in range(n)])
    return slope, intercept


def fit_slope(series):
    """Theil-Sen log-growth slope, shrunk toward zero when the
    history is short."""
    n = len(series)
    if n < 2:
        return 0.0
    slope, _ = theil_sen(series)
    slope *= n / (n + SHRINK_K)
    return clamp(slope, -0.25, 0.28)


def quality(game, visits):
    """Staying-power proxy in [0, 1] from favorites share and session
    length."""
    fav = game.get("favorites") or 0
    sess = game.get("avg_session_min") or 0
    fav_ratio = (fav / visits) if visits > 0 else 0.0
    q_fav = clamp(fav_ratio / 0.10, 0.0, 1.0)
    q_sess = clamp(sess / 25.0, 0.0, 1.0)
    return Q_FAV_W * q_fav + (1.0 - Q_FAV_W) * q_sess


def project(visits, level, slope, q, week_mult):
    """Projected total visits 30 days out: current visits plus 30 days
    of daily visits growing at the fitted rate, the rate decaying as
    staying power runs out."""
    g = clamp(math.expm1(slope) * week_mult, -0.10, 0.30)
    decay = DECAY_A + DECAY_B * q
    total = float(visits)
    cur = float(level)
    for t in range(1, HORIZON + 1):
        gt = g * (decay ** t) if g > 0 else g
        cur *= 1.0 + gt
        if cur < 0:
            cur = 0.0
        total += cur
    return total


def platform_drift(games):
    """Median recent-week / prior-week daily visits among established
    games (>= 25k visits). Above ~1.1 the platform is surging, around
    1.0 it is flat, below ~0.9 it is fading."""
    ratios = []
    for g in games:
        try:
            if (g.get("visits") or 0) < ELIGIBLE_MAX:
                continue
            dv = g.get("daily_visits") or []
            if len(dv) < 14:
                continue
            prior = sum(dv[:7]) / 7.0
            if prior <= 0:
                continue
            ratios.append((sum(dv[7:14]) / 7.0) / prior)
        except Exception:
            continue
    if not ratios:
        return 1.0
    return median(ratios)


def score_game(game, week_mult):
    """Return (score, slope, young) for an eligible game, or None if
    the game cannot be scored. Score is projected total / 100k after
    spike and age penalties; young marks the launch lane."""
    try:
        visits = game.get("visits")
        daily = game.get("daily_visits")
        if not isinstance(visits, (int, float)) or not isinstance(daily, list):
            return None
        daily = [float(v) for v in daily if isinstance(v, (int, float))]
        if not daily:
            return None
        live = live_series(daily)
        if not live or sum(live) <= 0:
            return None
        n = len(live)
        q = quality(game, visits)
        young = n < 3
        if young:
            # One or two live days: no slope to trust. Assume fast
            # launch growth and demand a strong level and quality.
            level = float(live[-1])
            if level < YOUNG_LEVEL or q < YOUNG_Q:
                return None
            slope = 0.12
        else:
            series = winsorise(live)
            slope = fit_slope(series)
            level = median(series[-3:]) * math.exp(slope)
            if n >= 8:
                # A level far above what the early trend extrapolates
                # to is a late spike, not growth: cap it there.
                es, ei = theil_sen(series[:n - 3])
                trend = math.expm1(ei + es * (n - 1))
                level = min(level, TREND_CAP * max(trend, 0.0) + 150.0)
        total = project(visits, level, slope, q, week_mult)
        score = total / BREAKOUT_BAR
        # One-day spike penalty on the raw series (only meaningful
        # with some history).
        if n >= 6:
            share = max(live) / sum(live)
            if share > SPIKE_THRESH:
                score *= max(0.20, 1.0 - (share - SPIKE_THRESH) * SPIKE_RATE)
        # Fade penalty: a spike that is already fading ends the
        # window far below its recent peak; a genuine grower ends at
        # or near it. Measured on the raw series.
        if n >= 5:
            recent = live[-5:]
            peak = max(recent)
            if peak > 0:
                fade = ((recent[-1] + recent[-2]) / 2.0) / peak
                if fade < FADE_MIN:
                    score *= max(0.25, fade / FADE_MIN)
        # Very short histories carry extra uncertainty.
        if 3 <= n <= 4:
            score *= SHORT_FACTOR
        # Old games rarely break out.
        age = game.get("days_since_release") or 0
        if age > AGE_THRESH:
            score *= max(0.30, 1.0 - (age - AGE_THRESH) * AGE_RATE)
        return score, slope, young
    except Exception:
        return None


def rank_snapshot(snap):
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    week_mult = clamp(drift ** WEEK_EXP if drift > 0 else 1.0, 0.92, 1.12)
    if drift < 0.90:
        # Dead or near-dead week: only an overwhelming projection
        # earns a pick, so the answer is normally empty.
        cap, bar = 2, DEAD_WEEK_BAR
    elif drift < 0.99:
        cap, bar = CAP_QUIET, PICK_BAR
    elif drift < 1.10:
        cap, bar = CAP_NORMAL, PICK_BAR
    else:
        cap, bar = MAX_PICKS, PICK_BAR
    scored = []
    launches = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        visits = g.get("visits")
        if not isinstance(gid, str) or not isinstance(visits, (int, float)):
            continue
        if visits >= ELIGIBLE_MAX:
            continue
        res = score_game(g, week_mult)
        if res is None:
            continue
        score, slope, young = res
        if young:
            if drift >= 1.0 and score >= YOUNG_BAR:
                launches.append((score, slope, gid))
        elif score >= bar:
            scored.append((score, slope, gid))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    launches.sort(key=lambda t: (-t[0], -t[1], t[2]))
    picks = [gid for _, _, gid in scored[:cap]]
    for _, _, gid in launches[:YOUNG_MAX]:
        if len(picks) < cap and gid not in picks:
            picks.append(gid)
    seen = set()
    unique = []
    for gid in picks:
        if gid not in seen:
            seen.add(gid)
            unique.append(gid)
    return unique[:MAX_PICKS]


def solve_text(text):
    try:
        snap = json.loads(text)
        ranked = rank_snapshot(snap)
    except Exception:
        ranked = []
    return json.dumps({"ranked": ranked}) + "\n"


def main(argv):
    if len(argv) >= 3:
        try:
            with open(argv[1], "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            text = ""
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(solve_text(text))
        return 0
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if not name.endswith(".in"):
                continue
            stem = name[:-3]
            try:
                with open(os.path.join("/input", name), "r", encoding="utf-8") as f:
                    text = f.read()
                out = solve_text(text)
            except Exception:
                out = json.dumps({"ranked": []}) + "\n"
            with open(os.path.join("/output", stem + ".out"), "w", encoding="utf-8") as f:
                f.write(out)
        return 0
    text = sys.stdin.read()
    sys.stdout.write(solve_text(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
