"""Shared model tests (docs/ARCHITECTURE.md). A model is skipped until its __main__ stops saying "not built yet"."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from contracts import validate_events, validate_predictions

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"
ROOT = Path(__file__).parent.parent


def run(model, events: pd.DataFrame, job: Path):
    job.mkdir(parents=True, exist_ok=True)
    events.to_csv(job / "events.csv", index=False)
    r = subprocess.run([sys.executable, "-m", f"models.{model}", str(job)], cwd=ROOT, capture_output=True, text=True)
    if "not built yet" in r.stderr:
        pytest.skip(f"{model} not built yet")
    assert r.returncode == 0, r.stderr
    return json.loads((job / "predictions" / f"{model}.json").read_text())


@pytest.fixture
def fixture_events():
    return pd.read_csv(FIXTURE, dtype=str, keep_default_na=False)


@pytest.mark.parametrize("model", ["win", "next", "shot"])
def test_output_passes_contract_one_entry_per_row(model, fixture_events, tmp_path):
    out = run(model, fixture_events, tmp_path)
    validate_predictions(out, validate_events(FIXTURE), model)
    assert len(out["predictions"]) == len(fixture_events)


@pytest.mark.parametrize("model", ["win", "next", "shot"])
def test_no_future(model, fixture_events, tmp_path):
    full = run(model, fixture_events, tmp_path / "full")["predictions"]
    cut = fixture_events.iloc[:-5]
    assert (cut["half"] == "2").any()
    short = run(model, cut, tmp_path / "cut")["predictions"]
    assert short == full[:len(short)]


@pytest.mark.parametrize("model", ["win", "next", "shot"])
def test_empty_position_and_actor_do_not_crash(model, fixture_events, tmp_path):
    blank = fixture_events.assign(x_m="", y_m="", actor_id="")
    run(model, blank, tmp_path)
