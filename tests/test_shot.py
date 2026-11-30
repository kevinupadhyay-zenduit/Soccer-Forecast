"""Shot model tests (docs/MODEL_3_SCORING.md). Shared contract and no-future tests are in test_models_shared.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts import CLASSES, validate_events
from models.shot.__main__ import main
from models.shot.model import GOAL_PER_SHOT, WINDOW, base_rate, features, geometry, labels

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"


def run(events, job):
    job.mkdir(parents=True, exist_ok=True)
    events.to_csv(job / "events.csv", index=False)
    main(job)
    return json.loads((job / "predictions" / "shot.json").read_text())["predictions"]


@pytest.fixture
def fixture_events():
    return validate_events(FIXTURE)


def rows(*specs, half=1):
    return pd.DataFrame([{"half": half, "class": c, "team": t} for c, t in specs])


def test_labels_by_hand_15_rows():
    # A Shot by B at row 2; a Goal by A at row 14. WINDOW = 10 rows ahead, both teams count as rows.
    half = rows(("Pass", "B"), ("Pass", "A"), ("Shot", "B"), ("Pass", "A"),
                *[("Pass", "A")] * 10, ("Goal", "A"))
    assert WINDOW == 10 and len(half) == 15
    assert list(labels(half)) == [
        1,  # B: B's shot is 2 rows ahead
        0,  # A: the shot ahead is B's
        0,  # the shot itself: no later B attempt
        0,  # A: the goal is 11 rows ahead, outside the window
        1,  # A: the goal is exactly 10 rows ahead
        1, 1, 1, 1, 1, 1, 1, 1, 1,
        0,  # the goal itself: nothing after it
    ]


def test_labels_never_look_past_half_time():
    events = pd.concat([rows(("Pass", "A"), ("Pass", "A")), rows(("Goal", "A"), half=2)], ignore_index=True)
    assert list(labels(events)) == [0, 0, 0]


def test_base_rate_is_first_half_share_of_positive_rows(fixture_events):
    # Fixture 1st half, by hand: rows 4, 6, 7, 17 and 20 are negative, the other 15 positive.
    assert base_rate(fixture_events) == 15 / 20


def test_output_fields(fixture_events, tmp_path):
    out = run(fixture_events, tmp_path)
    assert [e["in_sample"] for e in out] == list(fixture_events["half"] == "1")
    assert [e["team"] for e in out] == list(fixture_events["team"])
    for e in out:
        assert e["p_goal_estimate"] == pytest.approx(e["p_shot"] * GOAL_PER_SHOT, abs=1e-6)


def test_missing_events_file_exits_with_message(tmp_path):
    with pytest.raises(SystemExit, match="events.csv"):
        main(tmp_path)


def test_no_first_half_rows_exits_with_message(fixture_events, tmp_path):
    second = fixture_events[fixture_events["half"] == "2"].copy()
    second["event_id"] = [str(i) for i in range(1, len(second) + 1)]
    with pytest.raises(SystemExit, match="1st-half"):
        run(second, tmp_path)


def test_geometry_near_goal_beats_halfway_line():
    dist, angle = geometry(np.array([45.0, 0.0]), np.array([0.0, 0.0]))
    assert dist[0] < dist[1] and angle[0] > angle[1]


def test_features_flag_missing_positions_and_one_class_per_row(fixture_events):
    X = features(fixture_events)
    assert list(X.columns) == ["dist", "angle", "no_pos", *CLASSES]
    missing = (fixture_events["x_m"] == "").to_numpy()
    assert missing.sum() == 2 and (X["no_pos"].to_numpy() == missing).all()
    assert X.loc[missing, ["dist", "angle"]].isna().all().all()
    assert X.loc[~missing, ["dist", "angle"]].notna().all().all()
    assert (X[CLASSES].sum(axis=1) == 1).all()
