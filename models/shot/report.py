"""python -m models.shot.report <job_dir>: score the 2nd half of <job_dir>/events.csv, model vs baseline.

Fit on the 1st half, score on the 2nd. Run it once, after the model is final."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from contracts import validate_events

from .model import ATTEMPTS, GOAL_PER_SHOT, USE_REGRESSION, WINDOW, base_rate, features, first_half, labels, regression

DIST_BINS = (0, 20, 35, 50, 70, 120)  # metres to the goal centre, for the table only


def episodes(events):
    """Attempts with no attempt by the same team in the WINDOW rows before it, same half."""
    half, cls, team = (events[c].tolist() for c in ("half", "class", "team"))
    last, count = {}, 0
    for i in range(len(cls)):
        if cls[i] in ATTEMPTS:
            key = (half[i], team[i])
            count += key not in last or i - last[key] > WINDOW
            last[key] = i
    return count


def main(job):
    events = validate_events(Path(job) / "events.csv")
    first = first_half(events)
    second = ~first
    y = labels(events)[second]
    p_reg, note = regression(events)
    rate = base_rate(events)
    p_base = np.full(second.sum(), rate)
    if p_reg is None:
        print(f"regression could not fit: {note}. Only the baseline is shown.")
        p_reg = p_base
    p_reg = p_reg[second]

    print(f"Shot model, 2nd half only. Fitted on {first.sum()} 1st-half rows, scored on {second.sum()} 2nd-half rows.")
    print(f"Model: {note}")
    print(f"Baseline: 1st-half positive rate {rate:.4f} for every row")
    print(f"Shipped in shot.json: {'regression' if USE_REGRESSION else 'baseline'}\n")
    b_reg, b_base = brier_score_loss(y, p_reg), brier_score_loss(y, p_base)
    print(pd.DataFrame({"Model": [f"{b_reg:.4f}", f"{1 - b_reg / b_base:+.3f}"],
                        "Baseline": [f"{b_base:.4f}", "0"]},
                       index=["Brier score (lower is better)", "Brier skill vs baseline"]).to_string())
    print(f"Rows / positive rows: {len(y)} / {y.sum()}")
    print(f"Separate shot episodes: {episodes(events[second])} "
          f"(positive rows come in clumps, so this is closer to the real sample size)\n")

    dist = pd.Series(features(events)["dist"].to_numpy()[second])
    bins = pd.cut(dist, DIST_BINS).cat.add_categories("unknown").fillna("unknown")
    table = pd.DataFrame({"actual": y, "model": p_reg, "baseline": p_base}).groupby(bins.to_numpy(), observed=True)
    print("2nd half by distance to goal (m): mean chance. Should generally fall as distance grows.")
    print(table.agg(rows=("actual", "size"), actual=("actual", "mean"), model=("model", "mean"),
                    baseline=("baseline", "mean")).round(3).to_string())

    goals = (events["class"][second] == "Goal").sum()
    print(f"\np_goal_estimate = p_shot x {GOAL_PER_SHOT:.3f} is a rough heuristic and is not scored "
          f"({goals} goal(s) in the 2nd half).")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m models.shot.report <job_dir>")
    main(sys.argv[1])
