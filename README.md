# Undervisited Radar

A small Python program that reads a snapshot of game visit records and
ranks the games most likely to break out — to pass 100,000 total visits
within the next 30 days — among those currently under 25,000 visits.

## How it works

For each eligible game the program:

- winsorises the 14 daily visit counts locally, so a one-day spike
  cannot masquerade as growth,
- fits a robust Theil–Sen log-growth slope to the daily counts
  (shrunk toward zero for short histories),
- takes the current daily level from the recent median, capped at
  what the early trend extrapolates to (a level far above the trend
  is a late spike, not growth),
- projects 30 days forward with the growth rate decaying at a speed
  set by a quality score built from the favorites share and the
  average session length (the staying-power signals),
- penalises one-day spikes, spikes already fading inside the window,
  very short histories, and old games,
- keeps only games whose projection plausibly clears 100,000 visits.

One/two-day launches get a separate, stricter lane that only opens in
strong weeks. The snapshot's established games also yield a platform
drift estimate (recent week versus the week before), which sets how
many picks are made; in a dead week only an overwhelming projection
earns a pick, so the answer is normally an empty list.

The program is deterministic: the same input always produces the
same output bytes. It uses only the Python standard library.

## Running it

With `/input` present (the grading setup), it processes every
`/input/<id>.in` file and writes `/output/<id>.out` for each:

    python3 main.py

With two path arguments it reads the first and writes the second:

    python3 main.py snapshot.in answer.out

With no arguments and no `/input`, it reads stdin and writes stdout:

    python3 main.py < snapshot.in > answer.out

Input is one JSON object: `{"snapshot_date": "...", "games": [...]}`
where each game has `id`, `visits`, `favorites`, `avg_session_min`,
`days_since_release`, and `daily_visits` (14 counts, oldest first).
Output is `{"ranked": ["g123", ...]}` with at most 10 game ids,
likeliest breakout first. On any malformed input it writes
`{"ranked": []}` rather than crashing.

## License

MIT — see LICENSE.
