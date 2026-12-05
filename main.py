#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (/input/<id>.in, or a path given on the command line)
and writes {"ranked": [...]} to /output/<id>.out (or the path given).

Method (see SPEC.md):
  1. Winsorize each game's daily series at cap = max(3 * median, 50),
     so a one-day spike cannot dominate the ranking.
  2. Recent level = mean of the last 3 winsorized days; recent log-slope =
     least-squares slope of log(max(v, 1)) over the last 7 winsorized days.
  3. Quality z from favorites share and session length, clipped to [-2, 2].
  4. Project each eligible game 30 days out: daily level grows by (1 + g)
     while the day is inside the horizon H = max(10 + 2*q, 2), then flat.
     Rank by projected total, ties by game id.
  5. A week gate decides how many to emit (or none): the average of the
     established games' second-half/first-half drift and the median
     eligible game's second-half/first-half ratio.

Pure standard library, deterministic, no randomness, no wall clock.
"""

import json
import math
import os
import sys
from glob import glob

FAVR_MEAN = 0.05246721000601697
FAVR_SD = 0.02984697492663668
SESS_MEAN = 13.898709677419355
SESS_SD = 7.748135707201969


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def winsorize(daily):
    cap = max(3.0 * median(daily), 50.0)
    return [v if v < cap else cap for v in daily]


def log_slope(series):
    """Least-squares slope of log(max(v, 1)) against day index."""
    n = len(series)
    if n < 2:
        return 0.0
    ys = [math.log(v if v > 1 else 1) for v in series]
    x_mean = (n - 1) / 2.0
    y_mean = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - x_mean
        num += dx * (y - y_mean)
        den += dx * dx
    return num / den if den else 0.0


def half_ratio(daily, h0):
    """Mean of the second half of the series over mean of the first half."""
    first = daily[:h0]
    second = daily[h0:]
    if not first or not second:
        return 1.0
    m_first = sum(first) / len(first)
    m_second = sum(second) / len(second)
    if m_first > 0:
        return m_second / m_first
    return 1.0 if m_second == 0 else 3.0


def project(game):
    """Projected total visits 30 days after the snapshot."""
    daily = game.get("daily_visits") or []
    if not daily:
        return float(game.get("visits", 0))
    w = winsorize(daily)
    level = sum(w[-3:]) / len(w[-3:])
    slope = log_slope(w[-7:])
    visits = game.get("visits", 0) or 0
    favr = (game.get("favorites", 0) or 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min", 0) or 0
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


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    if not eligible:
        return []

    # Week gate: is the platform drifting up, flat, or down?
    h0 = len(eligible[0].get("daily_visits") or []) // 2
    # Use the longest series length so h0 is consistent across games.
    for g in games:
        n = len(g.get("daily_visits") or [])
        if n // 2 > h0:
            h0 = n // 2
    if h0 == 0:
        gate = 1.0
    else:
        est_first = 0.0
        est_second = 0.0
        for g in games:
            if (g.get("visits", 0) or 0) >= 25000:
                daily = g.get("daily_visits") or []
                est_first += sum(daily[:h0])
                est_second += sum(daily[h0:])
        drift = est_second / est_first if est_first > 0 else 1.0
        ratios = []
        for g in eligible:
            daily = g.get("daily_visits") or []
            if len(daily) >= 2:
                ratios.append(min(half_ratio(daily, h0), 3.0))
        med = median(ratios) if ratios else 1.0
        gate = (drift + med) / 2.0

    if gate < 1.00:
        return []
    if gate < 1.10:
        limit = 3
    elif gate < 1.25:
        limit = 6
    else:
        limit = 10

    scored = sorted(
        ((project(g), str(g["id"])) for g in eligible),
        key=lambda item: (-item[0], item[1]),
    )
    return [gid for _, gid in scored[:limit]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        out_path = None
    else:
        ins = sorted(glob("/input/*.in"))
        if not ins:
            sys.stderr.write("no input file under /input\n")
            return 1
        in_path = ins[0]
        out_path = None
    if out_path is None:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
