#!/usr/bin/env python3
"""Undervisited Radar: rank the games likeliest to break out.

Reads a snapshot of game records and writes a ranked list of at most 10
eligible game ids (visits under 25,000) that are most likely to reach
100,000 total visits within the 30 days after the snapshot.

Method, in short:
  * For each eligible game, fit a robust log-linear trend (Theil-Sen)
    over its active days. The trend's endpoint is the current level
    and its slope the growth rate, shrunk toward zero when the
    history is short. A robust fit matters: a one-day spike barely
    moves it, while a least-squares fit (or a raw recent median) is
    dragged up by spike days that fade within days. Games whose
    history is dominated by a single day, or is extremely volatile,
    get their level marked down further.
  * Project 30 days of visits with growth that saturates: the log
    growth rate decays with a time constant set by a quality score
    built from the favorites share and the average session length,
    which proxy a game's staying power. Brand-new launches have no
    measurable slope, so they are given a drift-scaled, quality-
    weighted launch slope instead.
  * Classify the week from platform drift (recent vs earlier daily
    visits of established games). A negative drift means a week where
    nothing breaks out, so the answer is empty; stronger drift allows
    more picks at a lower projection bar.
  * Rank by projected total visits and keep only games that clear the
    week's bar, so weak weeks produce short or empty lists.

I/O contract: when /input exists, every *.in file there is processed
and each answer is written to /output/<stem>.out. For local testing,
input/output paths may be given as arguments; otherwise the program
reads stdin and writes stdout. Any per-case failure yields
{"ranked": []} rather than a crash. The program is deterministic:
no randomness, and ties break by game id.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000      # a game is eligible when visits < ELIGIBLE_MAX
TARGET = 100000           # breakout threshold for total visits
HORIZON = 30              # days after the snapshot
MAX_PICKS = 10

# Model constants (calibrated on the public practice snapshots).
SLOPE_SHRINK_K = 2.0      # slope *= n / (n + K) for n active days
SLOPE_CAP = 0.25          # max log-growth per day used in projection
SLOPE_FLOOR = -0.15       # min log-growth per day used in projection
LAUNCH_Q = 0.5            # launch slope for new games: LAUNCH_Q * drift * quality
TAU_MIN = 2.0             # staying-power horizon (days) at quality 0
TAU_MAX = 20.0            # staying-power horizon (days) at quality 1
SPIKE_THR = 0.30          # one day's share of the window above this = spike
SPIKE_PEN = 0.3           # level multiplier for spike-dominated histories
CV_THR = 1.15             # coefficient of variation above this = volatile
CV_PEN = 0.6              # level multiplier for volatile histories
DRIFT_MIN_GAMES = 10      # established games needed to trust the drift gate

# Week gates: (drift threshold, pick cap, projection bar).
VIRAL_DRIFT = 0.20
NORMAL_DRIFT = 0.10
CAP_QUIET, BAR_QUIET = 4, 70000.0
CAP_NORMAL, BAR_NORMAL = 6, 80000.0
CAP_VIRAL, BAR_VIRAL = 10, 50000.0


def _num(x, default=0.0):
    """Coerce to a finite float, else return the default."""
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    if len(s) % 2:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope_log(ys):
    """Least-squares slope of log1p(y) against day index (per-day log growth)."""
    n = len(ys)
    if n < 2:
        return 0.0
    ly = [math.log1p(max(y, 0.0)) for y in ys]
    mx = (n - 1) / 2.0
    my = _mean(ly)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ly):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _theil_sen(ys):
    """Theil-Sen log-linear trend: (slope per day, level at the last day).

    The slope is the median of all pairwise log slopes and the level
    comes from the median intercept, so a few spike days cannot drag
    either estimate the way they drag a least-squares fit.
    """
    n = len(ys)
    if n < 2:
        return 0.0, (float(ys[0]) if ys else 0.0)
    ly = [math.log1p(max(y, 0.0)) for y in ys]
    if n <= 24:
        slopes = [(ly[j] - ly[i]) / (j - i)
                  for i in range(n) for j in range(i + 1, n)]
    else:
        # Very long series (not expected in this task): use a fixed set
        # of pair offsets so the pair count stays bounded.
        slopes = []
        for off in (1, 2, 3, 4, 6, 9, 14, 21, 32):
            if off < n:
                slopes.extend((ly[i + off] - ly[i]) / off
                              for i in range(n - off))
    slope = _median(slopes)
    intercept = _median([ly[i] - slope * i for i in range(n)])
    level = math.expm1(intercept + slope * (n - 1))
    return slope, max(level, 0.0)


def _active_days(game):
    """Daily visits since release (drops pre-release leading zeros)."""
    daily = game.get("daily_visits")
    if not isinstance(daily, list):
        return []
    vals = [_num(v) for v in daily]
    age = game.get("days_since_release")
    if isinstance(age, (int, float)) and not isinstance(age, bool):
        age = int(age)
        if 0 < age < len(vals):
            vals = vals[len(vals) - age:]
    return vals


def _platform_drift(games):
    """Mean log ratio of recent-half to earlier-half daily visits,
    over established games (>= 25k visits). Returns (drift, count)."""
    logs = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if _num(g.get("visits"), 0.0) < ELIGIBLE_MAX:
            continue
        daily = g.get("daily_visits")
        if not isinstance(daily, list) or len(daily) < 4:
            continue
        vals = [_num(v) for v in daily]
        half = len(vals) // 2
        prior = _mean(vals[:half])
        recent = _mean(vals[len(vals) - half:])
        if prior > 0 and recent > 0:
            logs.append(math.log(recent / prior))
    if not logs:
        return 0.0, 0
    return _mean(logs), len(logs)


def _quality(game, visits):
    """Staying-power proxy in [0, 1] from favorites share and session length."""
    fav_ratio = _num(game.get("favorites")) / max(visits, 1.0)
    sess = _num(game.get("avg_session_min"))
    q = 0.5 * min(fav_ratio / 0.10, 1.0) + 0.5 * min(sess / 25.0, 1.0)
    return max(0.0, min(q, 1.0))


def _project(game, visits, act, drift):
    """Projected total visits 30 days after the snapshot."""
    if not act:
        return float(visits)
    n = len(act)
    quality = _quality(game, visits)
    ts_slope, ts_level = _theil_sen(act)
    level = ts_level if n >= 2 else float(act[0])
    if n >= 4:
        slope = ts_slope * n / (n + SLOPE_SHRINK_K)
    elif n >= 2:
        # Two or three days are too few for a trend; blend the noisy
        # observed slope with a launch assumption scaled by the week's
        # drift and the game's quality.
        observed = _slope_log(act) * n / (n + SLOPE_SHRINK_K)
        launch = max(drift, 0.0) * LAUNCH_Q * quality
        slope = 0.5 * observed + 0.5 * launch
    else:
        # A one-day-old launch: no slope to measure, so it rides the
        # week's drift in proportion to its quality.
        slope = max(drift, 0.0) * LAUNCH_Q * quality
    slope = max(SLOPE_FLOOR, min(slope, SLOPE_CAP))
    if n >= 7:
        # A history dominated by one day, or extremely volatile, is a
        # spike that fades rather than growth that lasts: mark the
        # level down so such games rarely clear the bar.
        total_act = sum(act)
        if total_act > 0 and max(act) / total_act > SPIKE_THR:
            level *= SPIKE_PEN
        mu = total_act / n
        if mu > 0:
            var = sum((x - mu) ** 2 for x in act) / n
            if math.sqrt(var) / mu > CV_THR:
                level *= CV_PEN
    tau = TAU_MIN + (TAU_MAX - TAU_MIN) * quality
    total = float(visits)
    # Daily level grows as level * exp(slope * tau * (1 - exp(-t/tau))):
    # log-growth saturates at slope * tau, so hot starts level off
    # instead of compounding without bound.
    for t in range(1, HORIZON + 1):
        total += level * math.exp(slope * tau * (1.0 - math.exp(-t / tau)))
    return total


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift, drift_n = _platform_drift(games)
    trusted = drift_n >= DRIFT_MIN_GAMES
    if trusted and drift < 0.0:
        # The whole platform is shrinking: a week where nothing breaks
        # out, and an empty list is the only scoring answer.
        return []
    if trusted and drift >= VIRAL_DRIFT:
        cap, bar = CAP_VIRAL, BAR_VIRAL
    elif trusted and drift >= NORMAL_DRIFT:
        cap, bar = CAP_NORMAL, BAR_NORMAL
    else:
        cap, bar = CAP_QUIET, BAR_QUIET

    scored = []
    seen = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid or gid in seen:
            continue
        seen.add(gid)
        visits = _num(g.get("visits"), None)
        if visits is None or visits >= ELIGIBLE_MAX:
            continue
        act = _active_days(g)
        proj = _project(g, visits, act, drift if trusted else 0.0)
        if proj >= bar:
            scored.append((proj, gid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [gid for _, gid in scored[: min(cap, MAX_PICKS)]]


def solve_text(text):
    """Parse snapshot JSON text and return the answer dict."""
    snapshot = json.loads(text)
    return {"ranked": rank_snapshot(snapshot)}


def _write_answer(path, answer):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(answer, separators=(",", ":")))
        f.write("\n")


def _solve_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as f:
            answer = solve_text(f.read())
    except Exception:
        answer = {"ranked": []}
    _write_answer(out_path, answer)


def main(argv):
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        for name in names:
            stem = name[: -len(".in")]
            _solve_file(os.path.join("/input", name),
                        os.path.join("/output", stem + ".out"))
        return 0
    if len(argv) >= 3:
        _solve_file(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        try:
            with open(argv[1], "r", encoding="utf-8-sig") as f:
                answer = solve_text(f.read())
        except Exception:
            answer = {"ranked": []}
        sys.stdout.write(json.dumps(answer, separators=(",", ":")) + "\n")
        return 0
    try:
        answer = solve_text(sys.stdin.read())
    except Exception:
        answer = {"ranked": []}
    sys.stdout.write(json.dumps(answer, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
