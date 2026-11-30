"""Shot model tests (docs/MODEL_3_SCORING.md). Shared contract and no-future tests are in test_models_shared.py."""
import pandas as pd

from models.shot.model import WINDOW, labels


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
