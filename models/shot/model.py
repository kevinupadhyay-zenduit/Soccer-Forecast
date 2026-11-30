"""Shot chance: will the acting team have a Shot or Goal in the next WINDOW events? Guide: docs/MODEL_3_SCORING.md."""
import numpy as np

WINDOW = 10  # events ahead, both teams count. A choice, not a fact
ATTEMPTS = ("Shot", "Goal")  # a goal is its own row, never also a Shot (checked on 117092 only)


def labels(events):
    """events: rows sorted by half, then time. 1 if the same team has an attempt in the next WINDOW rows
    of the same half. The acting team is not always the team with the ball (blocks, tackles)."""
    half, cls, team = (events[c].tolist() for c in ("half", "class", "team"))
    n = len(half)
    return np.array([int(any(cls[j] in ATTEMPTS and team[j] == team[i] and half[j] == half[i]
                             for j in range(i + 1, min(i + 1 + WINDOW, n))))
                     for i in range(n)], dtype=int)
