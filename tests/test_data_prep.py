from data_prep.__main__ import build_events
from contracts import validate_events


def act(label, team, frame, pos, pid, game="1 - 0:01"):
    a = {"gameTime": game, "label": label, "position": str(pos), "frame": frame, "team": team}
    if pid is not None:
        a["player_id"] = str(pid)
    return a


def test_frame_is_zero_based_and_position_joins_on_raw_frame():
    # Event frame 32 (1-indexed) must look up the GSR record at frame 32 and be stored as 31.
    gsr = {1: {"pos": {(32, 7): (10.0, 5.0), (31, 7): (-99.0, -99.0)}, "side": {7: "left"}},
           2: {"pos": {}, "side": {}}}
    df, _ = build_events([act("PASS", "left", 32, 1233, 7)], gsr)
    row = df.iloc[0]
    assert row["frame"] == 31 and row["time_ms"] == 1233
    assert (row["x_m"], row["y_m"]) == (10.0, 5.0)


def test_flip_clip_team_mapping_and_missing():
    gsr = {1: {"pos": {(10, 1): (20.0, 5.0), (20, 2): (-57.75, 36.0)}, "side": {1: "right", 2: "left", 3: "right"}},
           2: {"pos": {(10, 1): (20.0, 5.0)}, "side": {1: "left"}}}
    actions = [
        act("PASS", "right", 10, 400, 1),                         # right attacks -x: flipped
        act("OUT", "left", 20, 800, 2),                           # clipped to the pitch
        act("DRIVE", "left", 30, 1200, None),                     # no actor: empty position
        act("OUT", "left", 40, 1600, 3),                          # actor on the other side, not tracked
        act("PASS", "left", 10, 400, 1, game="2 - 0:00"),         # half 2 left is team B
    ]
    df, stats = build_events(actions, gsr)
    assert list(df["team"]) == ["B", "A", "A", "A", "B"]
    assert (df.loc[0, "x_m"], df.loc[0, "y_m"]) == (-20.0, -5.0)
    assert (df.loc[1, "x_m"], df.loc[1, "y_m"]) == (-52.5, 34.0)
    assert df.loc[2, ["x_m", "y_m"]].isna().all() and df.loc[3, ["x_m", "y_m"]].isna().all()
    assert df.loc[2, "actor_id"] == "" and df.loc[0, "class"] == "Pass"
    assert stats["clipped"] == 1 and dict(stats["mismatch"]) == {"Out": 1}


def test_output_is_valid(tmp_path):
    gsr = {1: {"pos": {(10, 1): (20.0, 5.0)}, "side": {1: "left"}}, 2: {"pos": {}, "side": {}}}
    df, _ = build_events([act("PASS", "left", 10, 400, 1), act("GOAL", "left", 20, 800, None, game="2 - 0:01")], gsr)
    df.to_csv(tmp_path / "events.csv", index=False)
    validate_events(tmp_path / "events.csv")
