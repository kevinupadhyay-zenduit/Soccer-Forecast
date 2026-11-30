"""Turn one half's SoccerTrack GSR file into a compact track file for the replay page.

    python web/tracks.py <gsr_half.json> <half> <out_prefix>

Writes <out_prefix>.json (sizes and roster) and <out_prefix>.bin: little-endian int16 shaped
[frame][player][foot_x, foot_y, pitch_x_dm, pitch_y_dm]. MISSING where a player has no box that frame.
Frame k is video frame k (0-based), shown from k / fps seconds. Pitch positions are not flipped,
so they match the camera view. Display only: no model reads these.
"""
import json
import sys
from pathlib import Path

import ijson
import numpy as np

MISSING = -32768
# Same as data_prep: A is the left side in the 1st half, and sides swap at half time.
TEAM = {(1, "left"): "A", (1, "right"): "B", (2, "left"): "B", (2, "right"): "A"}


def convert(path, half):
    with open(path, "rb") as f:
        info = next(ijson.items(f, "info"))
    with open(path, "rb") as f:
        image = next(ijson.items(f, "images.item"))
    n = int(info["seq_length"])
    roster, rows = [], {}
    with open(path, "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a.get("supercategory") != "object":
                continue
            att, tid = a["attributes"], a["track_id"]
            team = TEAM[(half, att["team"])]
            if tid not in rows:
                rows[tid] = np.full((n, 4), MISSING, dtype="<i2")
                roster.append({"track_id": tid, "player_id": att["player_id"], "jersey": att.get("jersey", ""),
                               "role": att["role"], "team": team})
            elif next(p for p in roster if p["track_id"] == tid)["team"] != team:
                sys.exit(f"tracks: track {tid} changes side within half {half}")
            b, p = a["bbox_image"], a["bbox_pitch"]
            rows[tid][int(a["image_id"][-6:]) - 1] = (round(b["x"] + b["w"] / 2), round(b["y"] + b["h"]),
                                                      round(p["x_bottom_middle"] * 10), round(p["y_bottom_middle"] * 10))
    data = np.stack([rows[p["track_id"]] for p in roster], axis=1)
    meta = {"schema_version": 1, "half": half, "fps": int(info["frame_rate"]), "frames": n,
            "width": int(image["width"]), "height": int(image["height"]), "missing": MISSING,
            "fields": ["foot_x", "foot_y", "pitch_x_dm", "pitch_y_dm"], "players": roster}
    return meta, data


def main(src, half, out):
    meta, data = convert(src, int(half))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".bin").write_bytes(data.tobytes())
    out.with_suffix(".json").write_text(json.dumps(meta))
    print(f"tracks: {meta['frames']} frames x {len(meta['players'])} players -> {out}.bin/.json")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python web/tracks.py <gsr_half.json> <half> <out_prefix>")
    main(*sys.argv[1:])
