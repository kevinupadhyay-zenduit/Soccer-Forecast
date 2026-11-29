"""Validators for events.csv and the three prediction files. Formats: docs/ARCHITECTURE.md."""
import math

import pandas as pd

CLASSES = ["Pass", "Drive", "Header", "High Pass", "Out", "Cross", "Throw In", "Shot",
           "Ball Player Block", "Player Successful Tackle", "Free Kick", "Goal"]
EVENT_COLUMNS = ["event_id", "half", "time_ms", "frame", "class", "team", "actor_id", "x_m", "y_m"]
NEXT_KEYS = [f"{c}|{s}" for c in CLASSES for s in ("same", "other")]
X_MAX, Y_MAX = 52.5, 34.0
SUM_TOL = 1e-6


class ContractError(ValueError):
    pass


def _fail(problems):
    if problems:
        raise ContractError("; ".join(problems[:10]) + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""))


def validate_events(source):
    """source: path to events.csv or a DataFrame read with dtype=str. Raises ContractError."""
    df = pd.read_csv(source, dtype=str, keep_default_na=False) if not isinstance(source, pd.DataFrame) else source.astype(str).replace("nan", "")
    if list(df.columns) != EVENT_COLUMNS:
        raise ContractError(f"columns must be {EVENT_COLUMNS}, got {list(df.columns)}")
    bad = []
    for col in ("event_id", "half", "time_ms", "frame"):
        if not df[col].str.fullmatch(r"\d+").all():
            bad.append(f"{col} must be a non-negative integer")
    _fail(bad)
    ids, half, t, frame = (df[c].astype(int) for c in ("event_id", "half", "time_ms", "frame"))
    if list(ids) != list(range(1, len(df) + 1)):
        bad.append("event_id must be 1, 2, 3 ... in order")
    if not half.isin([1, 2]).all():
        bad.append("half must be 1 or 2")
    if not (pd.Series(list(zip(half, t))).is_monotonic_increasing):
        bad.append("rows must be sorted by half, then time_ms")
    if not df["class"].isin(CLASSES).all():
        bad.append(f"unknown class: {sorted(set(df['class']) - set(CLASSES))}")
    if not df["team"].isin(["A", "B"]).all():
        bad.append("team must be A or B")
    for col, limit in (("x_m", X_MAX), ("y_m", Y_MAX)):
        v = pd.to_numeric(df[col].replace("", float("nan")), errors="coerce")
        if (v.isna() & (df[col] != "")).any():
            bad.append(f"{col} must be a number or empty")
        if (v.abs() > limit).any():
            bad.append(f"{col} outside +-{limit}")
    if ((df["x_m"] == "") != (df["y_m"] == "")).any():
        bad.append("x_m and y_m must both be empty or both set")
    _fail(bad)
    return df


def _prob(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1


def _check_entry(model, e):
    if model == "win":
        keys = ("p_a_win", "p_draw", "p_b_win")
        if not all(_prob(e.get(k)) for k in keys):
            return "win probabilities must be numbers in [0, 1]"
        if abs(sum(e[k] for k in keys) - 1) > SUM_TOL:
            return "win probabilities must sum to 1"
    elif model == "next":
        if not isinstance(e.get("in_sample"), bool):
            return "in_sample must be true or false"
        p = e.get("probs")
        if not isinstance(p, dict) or sorted(p) != sorted(NEXT_KEYS):
            return "probs must have exactly the 24 class|same/other keys"
        if not all(_prob(v) for v in p.values()) or abs(sum(p.values()) - 1) > SUM_TOL:
            return "probs must be in [0, 1] and sum to 1"
    elif model == "shot":
        if not isinstance(e.get("in_sample"), bool):
            return "in_sample must be true or false"
        if e.get("team") not in ("A", "B"):
            return "team must be A or B"
        if not (_prob(e.get("p_shot")) and _prob(e.get("p_goal_estimate"))):
            return "p_shot and p_goal_estimate must be numbers in [0, 1]"
    return None


def validate_predictions(obj, events, model):
    """obj: parsed predictions JSON. events: validated events DataFrame. Raises ContractError."""
    if model not in ("win", "next", "shot"):
        raise ContractError(f"unknown model {model!r}")
    if not isinstance(obj, dict) or obj.get("schema_version") != 1 or obj.get("model") != model:
        raise ContractError(f'need schema_version 1 and model "{model}"')
    preds = obj.get("predictions")
    if not isinstance(preds, list) or len(preds) != len(events):
        raise ContractError(f"need one prediction per event row ({len(events)}), got {len(preds) if isinstance(preds, list) else preds!r}")
    bad = []
    for i, (e, (_, row)) in enumerate(zip(preds, events.iterrows())):
        if (e.get("event_id"), e.get("half"), e.get("time_ms")) != (int(row["event_id"]), int(row["half"]), int(row["time_ms"])):
            bad.append(f"entry {i}: event_id, half, time_ms do not match events row")
            continue
        msg = _check_entry(model, e)
        if msg:
            bad.append(f"entry {i}: {msg}")
    _fail(bad)
