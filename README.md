# Undervisited Radar

A forecaster for the make.fun "Undervisited Radar: Rank the Next Roblox
Breakout" bounty. Given one snapshot of game records, it writes a ranked
list of at most 10 eligible games (under 25,000 total visits) that it
expects to pass 100,000 visits within the next 30 days, likeliest first.

## How it works

For each eligible game the program fits a robust log-linear trend
(Theil–Sen) over the game's active days: the trend's endpoint is the
current daily level and its slope the growth rate. A robust fit is the
point — a one-day spike that fades barely moves it, while a plain
recent average is dragged up by exactly those spike days. Histories
dominated by a single day, or extremely volatile ones, get their level
marked down further. Brand-new launches (one to three days of history)
have no measurable trend, so they get a launch slope scaled by the
week's platform drift and by a quality score built from the favorites
share and average session length; that same quality score sets how
long growth is assumed to last in a saturating 30-day projection.

The week itself is classified from platform drift — recent versus
earlier daily visits across established games (25,000+ visits). A
shrinking platform means a week where nothing breaks out, so the
answer is an empty list. Stronger drift allows more picks at a lower
projection bar; weak weeks stay short. Games are ranked by projected
total visits and only those clearing the week's bar are listed.

The constants were calibrated on the twelve public practice snapshots.
On those, the program passes 11 of 12 at the 0.4 bar (mean score
0.75) plus the worked example at 1.0. It will still miss games that
are flat at the snapshot and only start rising afterwards — nothing in
the snapshot shows those.

## Running it

Grader mode (what make.fun runs): the program reads every
`/input/<id>.in` and writes each answer to `/output/<id>.out`:

    python3 main.py

Local testing: pass an input and an output path, or use stdin/stdout:

    python3 main.py snapshot.in answer.out
    python3 main.py < snapshot.in > answer.out

Requires Python 3.13 (also runs on 3.12); standard library only. The
program is deterministic — no randomness, ties break by game id — and
runs in well under a second per snapshot. Malformed input yields
`{"ranked": []}` rather than a crash.

## License

MIT — see LICENSE.
