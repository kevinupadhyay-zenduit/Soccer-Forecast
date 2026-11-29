import copy
from pathlib import Path

import pandas as pd
import pytest

from contracts import CLASSES, ContractError, validate_events, validate_predictions
from contracts.validate import NEXT_KEYS

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"


@pytest.fixture
def events():
    return validate_events(FIXTURE)


def test_fixture_is_valid_and_covers_the_cases(events):
    assert set(events["class"]) == set(CLASSES)
    goals, shots = events[events["class"] == "Goal"], events[events["class"] == "Shot"]
    assert {(h, t) for h, t in zip(goals["half"], goals["team"])} == {("1", "A"), ("1", "B"), ("2", "A"), ("2", "B")}
    assert set(shots["half"]) == {"1", "2"}
    assert (events["actor_id"] == "").sum() == 1 and (events["x_m"] == "").sum() == 2


def test_fixture_goals_have_no_matching_shot(events):
    # Like the real data: a Goal row is not also a Shot row (same team, same half, within 10 events).
    for i, g in events[events["class"] == "Goal"].iterrows():
        near = events.iloc[max(0, i - 10):i + 1]
        same = near[(near["class"] == "Shot") & (near["team"] == g["team"]) & (near["half"] == g["half"])]
        assert same.empty


@pytest.mark.parametrize("change", [
    lambda d: d.drop(columns=["frame"]),
    lambda d: d.assign(half="3"),
    lambda d: d.assign(**{"class": "Dribble"}),
    lambda d: d.assign(team="left"),
    lambda d: d.assign(x_m="60.0"),
    lambda d: d.assign(y_m="-34.5"),
    lambda d: d.assign(x_m="abc"),
    lambda d: d.assign(time_ms="-5"),
    lambda d: d.iloc[::-1].reset_index(drop=True),
    lambda d: d.assign(event_id=[str(i) for i in range(2, len(d) + 2)]),
    lambda d: d.assign(x_m=["" if i == 0 else v for i, v in enumerate(d["x_m"])]),  # x empty, y set
])
def test_bad_events_are_rejected(events, change):
    with pytest.raises(ContractError):
        validate_events(change(events.copy()))


def _entries(events, **extra):
    return [{"event_id": int(r.event_id), "half": int(r.half), "time_ms": int(r.time_ms), **extra}
            for r in events.itertuples()]


GOOD = {
    "win": dict(p_a_win=0.5, p_draw=0.25, p_b_win=0.25),
    "next": dict(in_sample=True, probs={k: 1 / 24 for k in NEXT_KEYS}),
    "shot": dict(in_sample=False, team="A", p_shot=0.2, p_goal_estimate=0.03),
}


def _payload(events, model):
    return {"schema_version": 1, "model": model, "predictions": _entries(events, **GOOD[model])}


@pytest.mark.parametrize("model", GOOD)
def test_good_predictions_pass(events, model):
    validate_predictions(_payload(events, model), events, model)


def _break(model, kind):
    def f(p):
        e = p["predictions"]
        if kind == "short": del e[-1]
        elif kind == "version": p["schema_version"] = 2
        elif kind == "model": p["model"] = "other"
        elif kind == "order": e[0], e[1] = e[1], e[0]
        elif kind == "missing": del e[0][next(k for k in GOOD[model])]
        elif kind == "range" and model == "next": e[0]["probs"]["Pass|same"] = 1.5
        elif kind == "range": e[0][next(k for k in GOOD[model] if k not in ("in_sample", "team"))] = 1.5
        elif kind == "sum" and model == "win": e[0]["p_draw"] = 0.5
        elif kind == "sum" and model == "next": e[0]["probs"]["Pass|same"] = 0.9
        elif kind == "keys" and model == "next": e[0]["probs"].pop("Goal|other")
        elif kind == "team" and model == "shot": e[0]["team"] = "C"
        else: return False
        return True
    return f


@pytest.mark.parametrize("model", GOOD)
@pytest.mark.parametrize("kind", ["short", "version", "model", "order", "missing", "range", "sum", "keys", "team"])
def test_bad_predictions_are_rejected(events, model, kind):
    p = _payload(events, model)
    if not _break(model, kind)(p):
        pytest.skip("not applicable to this model")
    with pytest.raises(ContractError):
        validate_predictions(p, events, model)
