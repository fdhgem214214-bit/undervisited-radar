#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every /input/<id>.in snapshot and writes /output/<id>.out with
{"ranked": [...]}. Pure standard library, deterministic.

Method (see SPEC.md):
  1. Winsorize each game's daily series at cap = max(3 * median(daily), 50).
  2. Recent level = mean of the last 3 winsorized days; recent log-slope =
     least-squares slope of log(max(v, 1)) over the last 7 winsorized days
     (all days if the series is shorter than 7).
  3. Quality q from favorites rate and session length (pooled practice
     means/SDs), clipped to [-2, 2].
  4. Projected 30-day total: daily rate g = clip(slope, -0.05, 0.20),
     growth horizon H = max(10 + 2*q, 2) days; each of the next 30 days
     adds the current level, which grows by (1+g) for H steps, then
     stays flat. Rank eligible games (visits < 25000) by projected
     total, descending, ties by id ascending.
  5. Week gate: drift of established games (visits >= 25000) between
     the two halves of the series, averaged with the median eligible
     second-half / first-half ratio. gate < 1.00 -> []; otherwise the
     3-vs-6 pick tier uses the eligible median alone (< 1.10 -> top 3,
     else top 6 unless gate >= 1.25 -> top 10).
"""

import json
import math
import os
import sys
from pathlib import Path

FAVR_MEAN = 0.05246721000601697
FAVR_SD = 0.02984697492663668
SESS_MEAN = 13.898709677419355
SESS_SD = 7.748135707201969
# Week-gate thresholds: below GATE_EMPTY the week is treated as a
# no-breakout week; MED_SPLIT separates the 3-pick from the 6-pick tier
# on the eligible median; GATE_TOP separates the 6-pick from the 10-pick
# tier on the combined gate.
GATE_EMPTY = 1.00
MED_SPLIT = 1.10
GATE_TOP = 1.25


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def winsorize(daily):
    cap = max(3.0 * median(daily), 50.0)
    return [v if v < cap else cap for v in daily]


def log_slope(wins):
    ys = [math.log(v if v > 1 else 1.0) for v in wins[-7:]]
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def ratio(second, first):
    if first <= 0:
        return 1.0 if second <= 0 else 2.0
    return second / first


def project(game, wins):
    visits = game.get("visits", 0) or 0
    level = sum(wins[-3:]) / len(wins[-3:]) if wins else 0.0
    slope = log_slope(wins)
    favr = (game.get("favorites", 0) or 0) / visits if visits else 0.0
    sess = float(game.get("avg_session_min", 0) or 0)
    q = ((favr - FAVR_MEAN) / FAVR_SD + (sess - SESS_MEAN) / SESS_SD) / 2.0
    q = clip(q, -2.0, 2.0)
    g = clip(slope, -0.05, 0.20)
    horizon = max(10.0 + 2.0 * q, 2.0)
    total = float(visits)
    cur = level
    for day in range(30):
        total += cur
        if day < horizon:
            cur *= 1.0 + g
    return total


def rank_snapshot(data):
    games = data.get("games", []) or []
    eligible = []
    established = []
    for game in games:
        daily = [float(v) for v in (game.get("daily_visits") or [])]
        if not daily:
            continue
        wins = winsorize(daily)
        if (game.get("visits", 0) or 0) < 25000:
            eligible.append((game, wins, daily))
        else:
            established.append((game, wins, daily))
    if not eligible:
        return []

    # Week gate: second-half / first-half drift.
    h0 = len(eligible[0][2]) // 2
    if h0 < 1:
        h0 = 1
    ratios = []
    for _game, _wins, daily in eligible:
        ratios.append(ratio(sum(daily[h0:]) / max(len(daily[h0:]), 1),
                            sum(daily[:h0]) / max(len(daily[:h0]), 1)))
    med_r = median(ratios)
    drift = med_r
    if established:
        num = 0.0
        den = 0.0
        for _game, _wins, daily in established:
            num += sum(daily[h0:])
            den += sum(daily[:h0])
        if den > 0:
            drift = num / den
    gate = (drift + med_r) / 2.0

    if gate < GATE_EMPTY:
        return []
    # Pick-count tier: the 3-vs-6 split uses the eligible median alone,
    # because established-game drift is noisy for sizing (p06: drift 0.92
    # while the eligible median is 1.13, so the combined gate understates
    # it); the jump to 10 still needs the combined gate to clear GATE_TOP,
    # i.e. both signals agreeing the week is strong.
    limit = 3 if med_r < MED_SPLIT else 6 if gate < GATE_TOP else 10

    scored = []
    for game, wins, _daily in eligible:
        scored.append((project(game, wins), str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _score, gid in scored[:limit]]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_snapshot(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        process_file(Path(argv[1]), Path(argv[2]))
        return 0
    in_dir = Path(os.environ.get("RADAR_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("RADAR_OUTPUT_DIR", "/output"))
    if len(argv) >= 2:
        # Single case id, e.g. `python3 main.py p01`.
        case = argv[1]
        process_file(in_dir / (case + ".in"), out_dir / (case + ".out"))
        return 0
    for in_path in sorted(in_dir.glob("*.in")):
        process_file(in_path, out_dir / (in_path.stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
