"""Shot chance: will the acting team have a Shot or Goal in the next WINDOW events? Guide: docs/MODEL_3_SCORING.md."""
import numpy as np

WINDOW = 10  # events ahead, both teams count. A choice, not a fact
ATTEMPTS = ("Shot", "Goal")  # a goal is its own row, never also a Shot (checked on 117092 only)
# Rough heuristic, not fitted or validated: goals / (shots + goals) over ten matches, ignoring shot position.
GOAL_PER_SHOT = 44 / 310


def first_half(events):
    return (events["half"].astype(int) == 1).to_numpy()


def labels(events):
    """events: rows sorted by half, then time. 1 if the same team has an attempt in the next WINDOW rows
    of the same half. The acting team is not always the team with the ball (blocks, tackles)."""
    half, cls, team = (events[c].tolist() for c in ("half", "class", "team"))
    n = len(half)
    return np.array([int(any(cls[j] in ATTEMPTS and team[j] == team[i] and half[j] == half[i]
                             for j in range(i + 1, min(i + 1 + WINDOW, n))))
                     for i in range(n)], dtype=int)


def base_rate(events):
    """Share of 1st-half rows with a positive label."""
    return float(labels(events[first_half(events)]).mean())


def predict(events):
    """p_shot for every row, using the 1st half only. Returns (p_shot, note)."""
    rate = base_rate(events)
    return np.full(len(events), rate), f"base rate {rate:.3f}"
