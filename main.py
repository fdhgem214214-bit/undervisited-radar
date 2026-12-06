#!/usr/bin/env python3
"""Rank Roblox games likely to break out in the next 30 days.

For each snapshot in /input/<id>.in, write /output/<id>.out containing
{"ranked": [...]} with at most ten eligible game ids (visits < 25000),
best first. Pure standard library, deterministic.

Scoring idea, in brief:
- Cap one-day spikes before measuring anything, so a single viral day
  cannot masquerade as sustained growth.
- Measure each game's recent daily level and its recent log-growth trend,
  combine those with a quality signal (favourites share and session
  length), and project visits 30 days ahead.
- A week-level gate looks at whether the whole catalogue is heating up;
  in a cold week emit nothing, in a lukewarm week emit only the top few.
"""

import glob
import json
import math
import os

IN_DIR = os.environ.get("RADAR_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("RADAR_OUTPUT_DIR", "/output")

ELIGIBLE_MAX_VISITS = 25000
FORECAST_DAYS = 30

# Pooled mean / sd of the favourites ratio and session length across the
# eligible games of the practice snapshots; used to z-score quality.
FAV_MEAN = 0.05246721000601697
FAV_SD = 0.02984697492663668
SESSION_MEAN = 13.898709677419355
SESSION_SD = 7.748135707201969


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def middle(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def capped_series(daily):
    """Winsorize: no single day may exceed max(3 * median, 50)."""
    limit = max(3.0 * middle(daily), 50.0)
    return [day if day <= limit else limit for day in daily]


def least_squares_slope(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    top = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    bottom = sum((x - mean_x) ** 2 for x in xs)
    return top / bottom if bottom else 0.0


def forecast_total(game):
    """Visits now plus projected daily visits for the next 30 days."""
    series = capped_series(game["daily_visits"])

    # Recent level: average of the last three (capped) days.
    recent = series[-3:]
    level = sum(recent) / len(recent)

    # Recent trend: slope of log daily visits over the last seven days;
    # for a shorter series use the last len//2 days, at least two.
    if len(series) >= 7:
        window = series[-7:]
    else:
        window = series[-max(2, len(series) // 2):]
    logged = [math.log(day if day > 1 else 1) for day in window]
    slope = least_squares_slope(list(range(len(window))), logged)

    visits = game["visits"]
    fav_share = game["favorites"] / visits if visits else 0.0
    quality = (
        (fav_share - FAV_MEAN) / FAV_SD
        + (game["avg_session_min"] - SESSION_MEAN) / SESSION_SD
    ) / 2.0
    quality = clamp(quality, -2.0, 2.0)

    growth = clamp(slope, -0.05, 0.20)
    horizon = max(10.0 + 2.0 * quality, 2.0)

    total = float(visits)
    current = level
    for day in range(FORECAST_DAYS):
        total += current
        if day < horizon:
            current *= 1.0 + growth
    return total


def half_ratio(daily):
    """Second-half mean daily visits divided by first-half mean."""
    cut = len(daily) // 2
    first = daily[:cut]
    second = daily[cut:]
    first_mean = sum(first) / len(first) if first else 0.0
    second_mean = sum(second) / len(second) if second else 0.0
    if first_mean > 0:
        return second_mean / first_mean
    if second_mean == 0:
        return 1.0
    return float("inf")


def pick_count(games):
    """0, 3, 6 or 10, from the week gate."""
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return 0

    median_ratio = middle([half_ratio(g["daily_visits"]) for g in eligible])

    big = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if big:
        first_sum = sum(sum(g["daily_visits"][: len(g["daily_visits"]) // 2]) for g in big)
        second_sum = sum(sum(g["daily_visits"][len(g["daily_visits"]) // 2:]) for g in big)
        drift = second_sum / first_sum if first_sum > 0 else median_ratio
    else:
        drift = median_ratio

    gate = (drift + median_ratio) / 2.0
    if gate < 1.00:
        return 0
    if gate < 1.10:
        return 3
    if gate < 1.25:
        return 6
    return 10


def rank_games(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []
    ordered = sorted(eligible, key=lambda g: (-forecast_total(g), g["id"]))
    return [g["id"] for g in ordered[: pick_count(games)]]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(IN_DIR, "*.in"))):
        case = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as handle:
            snapshot = json.load(handle)
        answer = {"ranked": rank_games(snapshot)}
        with open(os.path.join(OUT_DIR, case + ".out"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer))


if __name__ == "__main__":
    main()
