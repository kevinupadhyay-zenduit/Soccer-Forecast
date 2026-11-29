# Model 1: win chance

Owner: Aryan. Branch: `feat/model-win`. Folder: `models/win/`.

Turns the current score and time left into Team A win, draw and Team B win. It is a formula. Nothing is trained, and one match cannot show the percentages are accurate.

## Input and output

- In: `<job_dir>/events.csv`. Uses `half`, `time_ms`, `class`, `team`.
- Out: `<job_dir>/predictions/win.json` with `p_a_win`, `p_draw`, `p_b_win`.

## Method

Each team's remaining goals are Poisson with mean `LAMBDA * r`, where `r` is the fraction of the match left.

| Constant | Value | Where it comes from |
| --- | --- | --- |
| `LAMBDA` | 2.2 goals per team per match | 44 goal events over 10 dataset matches. Includes our match |
| `HALF_S` | 47 minutes | 45 plus a guess of 2 for added time |
| `MAX_GOALS` | 12 | Cut-off for the sum |

Time left, using only the clock so far:

```
left_in_half = max(0, HALF_S - time_ms / 1000)
remaining    = left_in_half + (HALF_S if half == 1 else 0)
r            = remaining / (2 * HALF_S)
```

Never use the real length of a half. You would not know it during a live match.

## Core code

```python
from math import exp, factorial

LAMBDA, HALF_S, MAX_GOALS = 2.2, 47 * 60, 12

def pmf(mean):
    p = [exp(-mean) * mean**k / factorial(k) for k in range(MAX_GOALS + 1)]
    total = sum(p)
    return [v / total for v in p]

def win_probs(goals_a, goals_b, r, lam_a=LAMBDA, lam_b=LAMBDA):
    win = draw = loss = 0.0
    for i, pa in enumerate(pmf(lam_a * r)):
        for j, pb in enumerate(pmf(lam_b * r)):
            diff = goals_a + i - goals_b - j
            if diff > 0:
                win += pa * pb
            elif diff == 0:
                draw += pa * pb
            else:
                loss += pa * pb
    return win, draw, loss
```

## Build steps

1. `win_probs` plus the tests below.
2. Walk the rows in order. On a `Goal` row, add one to that team, then predict. The output means "after this event".
3. Write the JSON atomically, run the contract validator and the no-future test.
4. Run on the real file. Check the final score against the video, including how own goals are labelled.
5. Replay panel: three bars plus the score.

## Tests

- [ ] The three values sum to 1 (within 1e-9).
- [ ] At 0-0, A win equals B win.
- [ ] A goal raises the scorer's win chance.
- [ ] The same lead is safer with less time left.
- [ ] With `r = 0`, the actual result is 100%.

The last test is on the function. The event stream never says "full time", so the replay page shows the final result when the video ends.

## Optional, only after everything else works

Shift strength by shot share so far, keeping the total at `2 * LAMBDA`. Count `Shot` and `Goal` rows.

```python
K = 10  # guess: how many imaginary shots each team starts with
share_a = (shots_a + K) / (shots_a + shots_b + 2 * K)
lam_a = 2 * LAMBDA * share_a
lam_b = 2 * LAMBDA - lam_a
```

Show it as a variant. Do not claim it is better: one match cannot show that.

## Done when

- All tests and shared tests pass on the fixture.
- Real output exists and every goal moves the bars in the right direction.
- README line says: assumed goal rates, not validated.

## Later

With many matches (Wyscout public data), estimate `LAMBDA` and home or team strength, then check calibration: of all moments shown as 70%, about 70% should end that way.
