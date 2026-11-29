# Model 2: next move probability

Owner: Kevin. Branch: `feat/model-next`. Folder: `models/next/`.

Predicts the next event class and whether the same team or the other team does it. It counts what followed what in the 1st half and is tested on the 2nd.

## Input and output

- In: `<job_dir>/events.csv`. Uses `half`, `class`, `team`, `x_m`.
- Out: `<job_dir>/predictions/next.json` with `in_sample` and `probs` (24 keys: 12 classes x `same`/`other`).

## State and label

- State now: `(class, third)`.
- `third` from `x_m`, which already points the acting team toward +x: `def` below -17.5, `att` above 17.5, `mid` between, `unk` if empty.
- Label: `"<next class>|same"` or `"<next class>|other"`.
- Pairs never cross half time. The last row of a half has no label but still gets a prediction.

## Method

Blend each state's counts toward the overall frequencies:

```
P(next | state) = (count(state, next) + ALPHA * P(next)) / (n(state) + ALPHA)
P(next)         = (count(next) + 1) / (total + 24)
```

The `+1` keeps unseen outcomes above zero, so log loss stays finite.

## Core code

```python
from collections import Counter, defaultdict
from math import log

CLASSES = ["Pass", "Drive", "Header", "High Pass", "Out", "Cross", "Throw In",
           "Shot", "Ball Player Block", "Player Successful Tackle", "Free Kick", "Goal"]
OUTCOMES = [f"{c}|{s}" for c in CLASSES for s in ("same", "other")]

def fit(pairs):  # pairs: list of (state, outcome)
    overall = Counter(o for _, o in pairs)
    by_state = defaultdict(Counter)
    for state, outcome in pairs:
        by_state[state][outcome] += 1
    prior = {o: (overall[o] + 1) / (len(pairs) + len(OUTCOMES)) for o in OUTCOMES}
    return prior, by_state

def predict(model, state, alpha):
    prior, by_state = model
    counts = by_state.get(state, Counter())
    n = sum(counts.values())
    return {o: (counts[o] + alpha * prior[o]) / (n + alpha) for o in OUTCOMES}

def log_loss(preds, actual):
    return -sum(log(p[a]) for p, a in zip(preds, actual)) / len(actual)
```

## Build steps

1. Build `(state, outcome)` pairs per half.
2. Baseline first: predict `prior` for every row and write `next.json`. This unblocks the replay.
3. Choose `ALPHA` from `[1, 3, 10, 30, 100]`: fit on the first 70% of 1st-half pairs, score log loss on the last 30%.
4. Refit on the whole 1st half with that `ALPHA`.
5. Predict every row. Set `in_sample = true` for the 1st half.
6. Score the 2nd half once.

## Report (2nd half only)

| Metric | Model | Baseline |
| --- | --- | --- |
| Log loss (lower is better) | | |
| Top-1 accuracy | | |
| Top-3 accuracy | | |
| Rows | | |

Also list per-outcome hit rate and count. Pass and Drive are about 82% of events across the dataset, so a high accuracy can mean it only guesses those two.

Pass mark: lower log loss than the baseline.

## Tests

- [ ] Each `probs` sums to 1 and has 24 keys.
- [ ] A state never seen in training returns the prior.
- [ ] No pair crosses half time.
- [ ] Changing 2nd-half rows does not change fitted counts or `ALPHA`.
- [ ] Shared contract and no-future tests pass.

## Traps

- Tuning on the 2nd half. Once you do, there is no test set left.
- Using the next event's position or time as an input.
- Adding player, score and minute to the state. About 1,000 training rows split that thin become noise.

## If it beats the baseline and time remains

Back off in levels: `(class, third)` toward `class`, and `class` toward the prior. Or try the previous two classes. Choose on the 1st half only.

## Replay

Show the top 3 outcomes with percentages, labelled by team A or B.
