# Model 3: scoring chance

Owner: Sukhman. Branch: `feat/model-shot`. Folder: `models/shot/`.

Predicts the chance the acting team has a shot soon, then turns it into a rough goal estimate. This is the weakest of the three: one half holds very few shots.

## Input and output

- In: `<job_dir>/events.csv`. Uses `half`, `class`, `team`, `x_m`, `y_m`.
- Out: `<job_dir>/predictions/shot.json` with `in_sample`, `team`, `p_shot`, `p_goal_estimate`.

## Label

For row `i`: look at the next `WINDOW = 10` rows (both teams) in the same half. `y = 1` if any of them is a `Shot` or `Goal` by the same team as row `i`. The window may be shorter at the end of a half.

"Acting team" is not always the team with the ball (blocks, tackles). Accept that for now and say so.

## Features

| Feature | Definition |
| --- | --- |
| `dist` | Distance to the centre of the goal at (52.5, 0) |
| `angle` | Angle the 7.32 m goal mouth covers, in radians |
| `no_pos` | 1 if position is unknown |
| class flags | One column per event class |

Fill missing `dist` and `angle` with the 1st-half median.

## Core code

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOW, C, GOAL_PER_SHOT = 10, 0.1, 44 / 310

def labels(rows):  # rows: dicts for ONE half, in order
    return [int(any(n["class"] in ("Shot", "Goal") and n["team"] == r["team"]
                    for n in rows[i + 1:i + 1 + WINDOW]))
            for i, r in enumerate(rows)]

def geometry(x, y):
    dx = 52.5 - x
    dist = np.hypot(dx, y)
    angle = np.arctan2(7.32 * dx, dx**2 + y**2 - 3.66**2)
    return dist, np.where(angle < 0, angle + np.pi, angle)

def fit(X, y):
    if len(set(y)) < 2:
        return None  # nothing to learn, use the base rate
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=1000)).fit(X, y)
```

## Build steps

1. Write `labels` and test it by hand on 15 rows.
2. Baseline first: `p_shot` = 1st-half positive rate for every row. Write `shot.json`.
3. Build features, fit on the 1st half only.
4. Choose `C` from `[0.01, 0.1, 1]` on the last 30% of the 1st half. If that slice has no positives, keep 0.1.
5. Refit on the whole 1st half, predict all rows, mark the 1st half `in_sample`.
6. `p_goal_estimate = p_shot * GOAL_PER_SHOT`.
7. Score the 2nd half once.

## `GOAL_PER_SHOT`

`GOAL_PER_SHOT = 44 / 310` (0.14): 44 goals over 310 shots plus goals, from ten matches, ignoring shot position. In match 117092 a goal is its own `Goal` row and never also a `Shot` row, so shots and goals are counted separately (4 goals, 25 shots, 4 / 29 = 0.138). We only verified this labelling on our match. If you train on other matches, check it again.

## Report (2nd half only)

| Metric | Model | Baseline |
| --- | --- | --- |
| Brier score (lower is better) | | |
| Rows / positive rows | | |
| Separate shot episodes | | |

Positive rows come in clumps: one shot can mark up to 10 rows. Your real sample size is closer to the number of shots, maybe a dozen or so per half. Differences this small are likely noise.

Also draw predicted chance against distance. It should generally fall as distance grows. If not, check the coordinate flip first.

If the model does not beat the baseline, ship the baseline and say so.

## Tests

- [ ] Labels never look past half time or count the other team.
- [ ] A point near the goal has a smaller `dist` and larger `angle` than the halfway line.
- [ ] A half with no positives does not crash.
- [ ] Missing positions do not crash.
- [ ] Shared contract and no-future tests pass.

## Replay

Main number: "shot in next 10 events". Goal figure smaller, marked "rough estimate". For the other team, show its value from its own latest event with that time.

## Later

Train on many matches (Wyscout, or StatsBomb open data) and compare against `socceraction` VAEP. Map their event types to ours first.
