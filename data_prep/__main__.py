"""Build data/shared/events.csv from the SoccerTrack v2 files.

    python -m data_prep [soccertrack_dir] [out_dir]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import ijson
import pandas as pd

from contracts import EVENT_COLUMNS, validate_events
from contracts.validate import X_MAX, Y_MAX

MATCH = "117092"
# A is the left team in the 1st half. Sides swap at half time.
TEAM = {(1, "left"): "A", (1, "right"): "B", (2, "left"): "B", (2, "right"): "A"}
ATTRIBUTION = """# Data attribution

`events.csv` is derived from the SoccerTrack v2 dataset, match 117092
(event annotations and player positions).

- Source: https://huggingface.co/datasets/atomscott/soccertrack-v2
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Changes: events converted to one table, positions taken from the acting
  player's tracked pitch position and mirrored so the acting team attacks +x.
"""


def read_gsr(path, wanted):
    """Stream one GSR half file. wanted: set of (frame, player_id).
    Returns {"pos": {(frame, pid): (x, y)}, "side": {pid: "left"|"right"}}."""
    frames = {f for f, _ in wanted}
    pos, side = {}, {}
    with open(path, "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a.get("supercategory") != "object":
                continue
            pid = a["attributes"]["player_id"]
            side[pid] = a["attributes"]["team"]
            frame = int(a["image_id"][-6:])  # 1-indexed
            if frame in frames and (frame, pid) in wanted:
                p = a["bbox_pitch"]
                pos[(frame, pid)] = (p["x_bottom_middle"], p["y_bottom_middle"])
    return {"pos": pos, "side": side}


def build_events(actions, gsr):
    """actions: BAS records. gsr: {half: read_gsr result}. Returns (DataFrame, stats)."""
    rows, clipped, mismatch = [], 0, Counter()
    for a in actions:
        half = int(a["gameTime"].split(" - ")[0])
        event_side = a["team"]
        cls = a["label"].title()
        pid = int(a["player_id"]) if a.get("player_id") else None
        x = y = None
        if pid is not None:
            actor_side = gsr[half]["side"].get(pid)
            if actor_side not in (None, event_side):
                mismatch[cls] += 1
            p = gsr[half]["pos"].get((a["frame"], pid))  # raw 1-indexed frame
            if p:
                sign = 1 if event_side == "left" else -1  # flip by the event's team field
                x, y = sign * p[0] + 0.0, sign * p[1] + 0.0
                cx, cy = max(-X_MAX, min(X_MAX, x)), max(-Y_MAX, min(Y_MAX, y))
                clipped += (cx, cy) != (x, y)
                x, y = round(cx, 2), round(cy, 2)
        rows.append({"half": half, "time_ms": int(a["position"]), "frame": a["frame"] - 1,
                     "class": cls, "team": TEAM[(half, event_side)],
                     "actor_id": str(pid) if pid is not None else "", "x_m": x, "y_m": y})
    df = pd.DataFrame(rows).sort_values(["half", "time_ms"], kind="stable", ignore_index=True)
    df.insert(0, "event_id", range(1, len(df) + 1))
    return df[EVENT_COLUMNS], {"clipped": clipped, "mismatch": mismatch}


def report(df, stats):
    print(f"rows written: {len(df)}")
    print("rows per class:", df["class"].value_counts().to_dict())
    goals = df[df["class"] == "Goal"]["team"].value_counts()
    print(f"goals: A {goals.get('A', 0)}, B {goals.get('B', 0)}")
    print(f"rows with a position: {df['x_m'].notna().mean():.1%} ({df['x_m'].notna().sum()} of {len(df)})")
    print(f"rows clipped to the pitch: {stats['clipped']}")
    print("team mismatches (event team != actor's side) by class:", dict(stats["mismatch"]) or "none")
    print("Shot + Goal per team per half:")
    sg = df[df["class"].isin(["Shot", "Goal"])].groupby(["half", "team", "class"]).size().unstack(fill_value=0)
    print(sg.reindex(columns=["Shot", "Goal"], fill_value=0).to_string())


def main(src, out):
    src, out = Path(src), Path(out)
    actions = json.load(open(src / "bas" / MATCH / f"{MATCH}_12_class_events.json"))["actions"]
    files = {1: "1st", 2: "2nd"}
    gsr = {}
    for half, name in files.items():
        wanted = {(a["frame"], int(a["player_id"])) for a in actions
                  if a.get("player_id") and int(a["gameTime"].split(" - ")[0]) == half}
        gsr[half] = read_gsr(src / "gsr" / MATCH / f"{MATCH}_{name}.json", wanted)
    df, stats = build_events(actions, gsr)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "events.csv", index=False)
    validate_events(out / "events.csv")
    (out / "ATTRIBUTION.md").write_text(ATTRIBUTION)
    report(df, stats)


if __name__ == "__main__":
    main(*(sys.argv[1:3] or ["data/soccertrack", "data/shared"]))
