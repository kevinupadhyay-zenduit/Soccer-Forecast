"""Experimental position-updated shot chance (models/shot/live.py). Fake fixture and fake tracking only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts import validate_events
from models.shot import live
from models.shot.__main__ import main as shot_main
from models.shot.live import (FPS, MAX_CARRY_S, MIN_SEEN, STEP_FRAMES, TRAIL_FRAMES, carries, estimates, fitted,
                              trailing)
from models.shot.model import features

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"
# Fixture Drives: (event_id, half, frame, sign of the flip). A is left in the 1st half, B in the 2nd.
DRIVES = [(2, 1, 75, 1), (22, 2, 80, 1), (28, 2, 400, -1)]


@pytest.fixture
def fixture_events():
    return validate_events(FIXTURE)


def write_gsr(path, players):
    """A tiny GSR file. players: {actor_id: {0-based frame: (raw x, raw y)}}."""
    anns = [{"supercategory": "pitch", "image_id": "1000000001"}]
    anns += [{"supercategory": "object", "image_id": f"1000{f + 1:06d}", "attributes": {"player_id": a, "team": "left"},
              "bbox_pitch": {"x_bottom_middle": x, "y_bottom_middle": y}}
             for a, frames in players.items() for f, (x, y) in frames.items()]
    path.write_text(json.dumps({"annotations": anns}))


def tracks_for(events, speed=0.0):
    """Raw positions for each Drive's actor: at the event spot, moving toward the goal its team attacks
    at speed m/s from the Drive frame on. Returns {half: {actor: {frame: (x, y)}}}."""
    out = {1: {}, 2: {}}
    for eid, half, frame, sign in DRIVES:
        r = events.iloc[eid - 1]
        x, y = float(r["x_m"]), float(r["y_m"])
        out[half][r["actor_id"]] = {f: (sign * (x + speed * max(0, f - frame) / FPS), sign * y)
                                    for f in range(frame - 20, frame + MAX_CARRY_S * FPS + 20)}
    return out


def flat(players):
    """tracks_for output in read_tracks' shape: {half: {(frame, actor): (x, y)}}."""
    return {h: {(f, a): xy for a, fr in actors.items() for f, xy in fr.items()} for h, actors in players.items()}


def job(tmp_path, events, players):
    tmp_path.mkdir(parents=True, exist_ok=True)
    events.to_csv(tmp_path / "events.csv", index=False)
    paths = []
    for half in (1, 2):
        write_gsr(tmp_path / f"gsr{half}.json", players[half])
        paths.append(tmp_path / f"gsr{half}.json")
    return paths


def run_live(tmp_path, events, players):
    paths = job(tmp_path, events, players)
    live.main(tmp_path, paths)
    return json.loads((tmp_path / "predictions" / "shot_live.json").read_text())


def test_fit_is_the_one_behind_shot_json(fixture_events, tmp_path):
    fixture_events.to_csv(tmp_path / "events.csv", index=False)
    shot_main(tmp_path)
    shot = [e["p_shot"] for e in json.loads((tmp_path / "predictions" / "shot.json").read_text())["predictions"]]
    p = fitted(fixture_events).predict_proba(features(fixture_events))[:, 1]
    assert [round(float(v), 6) for v in p] == shot


def test_live_output_is_separate_and_leaves_shot_json_unchanged(fixture_events, tmp_path):
    fixture_events.to_csv(tmp_path / "events.csv", index=False)
    shot_main(tmp_path)
    before = (tmp_path / "predictions" / "shot.json").read_bytes()
    out = run_live(tmp_path, fixture_events, tracks_for(fixture_events, speed=5.0))
    assert (tmp_path / "predictions" / "shot.json").read_bytes() == before
    assert out["model"] == "shot_live" and out["label"] == "Experimental position-updated estimate"
    assert "event-time predictions only" in out["note"]
    assert out["estimates"] and all(0 <= e["p_shot"] <= 1 for e in out["estimates"])


def test_carries_only_follow_drives_and_stop_at_the_next_event_or_max_carry():
    def ev(*rows):
        return pd.DataFrame([{"event_id": str(i + 1), "half": str(h), "time_ms": str(t), "frame": str(t // 40),
                              "class": c, "team": "A", "actor_id": a, "x_m": "0", "y_m": "0"}
                             for i, (h, t, c, a) in enumerate(rows)])
    step_ms = STEP_FRAMES * 1000 // FPS
    got = dict(carries(ev((1, 0, "Drive", "p"), (1, 2000, "Pass", "p"), (1, 3000, "Pass", "q"),
                          (1, 4000, "Drive", ""), (1, 5000, "Drive", "q"), (1, 60000, "Pass", "q"),
                          (1, 61000, "Drive", "r"), (2, 61500, "Pass", "s"))))
    assert sorted(got) == [0, 4, 6]  # Drives with an actor only
    assert got[0] == list(range(STEP_FRAMES, 50, STEP_FRAMES))  # stops before the Pass at 2.0 s (frame 50)
    assert got[4][-1] - 125 == MAX_CARRY_S * FPS  # 55 s without an event: capped after MAX_CARRY_S
    assert len(got[6]) == MAX_CARRY_S * 1000 // step_ms  # a 2nd-half event does not end a 1st-half carry


def test_trailing_mean_uses_only_this_frame_and_earlier():
    pos = {(f, "p"): (float(f), -float(f)) for f in range(40)}
    assert tuple(trailing(pos, "p", 20)) == (15.0, -15.0)  # mean of frames 10..20
    later = {**pos, **{(f, "p"): (999.0, 999.0) for f in range(21, 40)}}
    assert tuple(trailing(later, "p", 20)) == (15.0, -15.0)
    gaps = {k: v for k, v in pos.items() if k[0] > 20 - MIN_SEEN}  # frames 15..20 seen: exactly MIN_SEEN
    assert trailing(gaps, "p", 20) is not None
    assert trailing({k: v for k, v in gaps.items() if k[0] != 15}, "p", 20) is None
    assert TRAIL_FRAMES == 11


def test_estimates_stop_for_good_when_tracking_drops(fixture_events):
    players = tracks_for(fixture_events)
    a2 = fixture_events.iloc[1]["actor_id"]
    players[1][a2] = {f: p for f, p in players[1][a2].items() if not 96 <= f <= 104}  # back again from frame 105
    m = fitted(fixture_events)
    first = [e["frame"] for e in estimates(fixture_events, flat(players), m) if e["event_id"] == 2]
    assert first == [80, 85, 90, 95, 100]  # 100 still sees frames 90..95 (6); 105 sees 95 and 105 only


def test_standing_still_reproduces_the_event_time_prediction_in_both_flips(fixture_events, tmp_path):
    fixture_events.to_csv(tmp_path / "events.csv", index=False)
    shot_main(tmp_path)
    shot = json.loads((tmp_path / "predictions" / "shot.json").read_text())["predictions"]
    out = run_live(tmp_path / "live", fixture_events, tracks_for(fixture_events, speed=0.0))["estimates"]
    for eid, *_ in DRIVES:
        mine = [e for e in out if e["event_id"] == eid]
        r = fixture_events.iloc[eid - 1]
        assert mine and all((e["x_m"], e["y_m"]) == (float(r["x_m"]), float(r["y_m"])) for e in mine)
        assert {e["p_shot"] for e in mine} == {shot[eid - 1]["p_shot"]}


def test_value_is_the_model_output_whichever_way_the_player_runs(fixture_events):
    m = fitted(fixture_events)
    moves = set()
    for speed in (6.0, -6.0):  # toward the goal, then away from it
        out = estimates(fixture_events, flat(tracks_for(fixture_events, speed)), m)
        for eid, *_ in DRIVES:
            mine = [e for e in out if e["event_id"] == eid]
            xs = [e["x_m"] for e in mine]
            assert xs == sorted(xs, reverse=speed < 0) and xs[0] != xs[-1]
            rows = pd.DataFrame([{"class": "Drive", "x_m": e["x_m"], "y_m": e["y_m"]} for e in mine])
            assert [e["p_shot"] for e in mine] == [round(float(p), 6) for p in m.predict_proba(features(rows))[:, 1]]
        p = [e["p_shot"] for e in out if e["event_id"] == 28]
        moves |= {np.sign(b - a) for a, b in zip(p, p[1:])}
    assert {-1, 1} <= moves  # the same spots give the same value, so one direction falls: nothing forces a rise


def test_no_future_events_or_tracking(fixture_events, tmp_path):
    players = tracks_for(fixture_events, speed=5.0)
    full = run_live(tmp_path / "full", fixture_events, players)["estimates"]
    cut_ms, cut_frame = 17000, 425  # the middle of the Drive at 16.0 s in the 2nd half
    events = fixture_events[(fixture_events["half"] == "1") | (fixture_events["time_ms"].astype(int) <= cut_ms)]
    players[2] = {a: {f: p for f, p in fr.items() if f <= cut_frame} for a, fr in players[2].items()}
    short = run_live(tmp_path / "cut", events, players)["estimates"]
    def upto(es):
        return [e for e in es if (e["half"], e["time_ms"]) <= (2, cut_ms)]
    assert upto(short) == upto(full) and len(upto(full)) > 0
    assert any(e["event_id"] == 28 and e["time_ms"] == cut_ms for e in upto(full))
