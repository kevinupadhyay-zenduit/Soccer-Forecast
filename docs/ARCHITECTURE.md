# Architecture

Annotated match files become one small table. Three models read it and each writes one JSON file. A static web page plays the video and shows the numbers.

```
data/soccertrack/bas  ─┐
                       ├─> data_prep ─> data/shared/events.csv
data/soccertrack/gsr  ─┘                      │
                              ┌───────────────┼───────────────┐
                          models/win     models/next     models/shot
                              │               │               │
                          win.json        next.json       shot.json
                              └───────────────┼───────────────┘
data/soccertrack/videos ──────────────> web/ (replay page)
```

## Stack (all free)

| Job | Tool |
| --- | --- |
| Language | Python 3.11+ (required) |
| Tables and math | pandas, numpy |
| Model 3 | scikit-learn `LogisticRegression` |
| Reading the 2.7 GB position files | ijson (streaming) |
| Tests | pytest |
| Data download | `hf` CLI (`huggingface_hub`) |
| Replay page | React, Vite, TypeScript, HTML5 `<video>` |
| Video resizing | FFmpeg |
| Code hosting | Git, GitHub |
| Editor | VS Code |
| Optional notebook | Google Colab free tier |

Claude Code is the one tool here that is not free: it needs a paid Claude plan or API credits. The project runs without it.

No backend, database, cloud server or GPU.

## Where to train

Train on your laptop. Model 1 has nothing to train, Model 2 counts about 1,000 rows and Model 3 fits a regression on the same. Each run should take seconds on a CPU.

| Option | Use it for | Catch |
| --- | --- | --- |
| Laptop | Everything (recommended) | Needs disk space for data prep and video |
| Google Colab free | Data prep if the laptop is short on disk | Sessions last at most 12 hours and local files are lost |
| Kaggle | Only if Phase 5 grows | Another place to move data |
| Hugging Face | Downloading the dataset | Free accounts cannot create Docker Spaces, so it is not our app host |

## What data each person needs

| Files | Size | Who needs them |
| --- | --- | --- |
| `bas/117092/` | under 1 MB | Whoever runs data prep |
| `gsr/117092/` | about 5.4 GB | Whoever runs data prep, once |
| `videos/117092/` | about 13.4 GB | Whoever runs the replay |
| `raw/117092/` | small, except one 318 MB XML | Optional: only if frame alignment needs `tracker_box_metadata.xml` |
| `ball/` | tiny | Nobody. It is reconstructed from events and leaks the future |
| `data/shared/events.csv` | tiny, committed to git | All three model builders |

Model builders need only the repo.

Download (accept the dataset conditions on its Hugging Face page first):

```bash
hf auth login
hf download atomscott/soccertrack-v2 --repo-type dataset \
  --include "bas/117092/*" "gsr/117092/*" \
  --local-dir data/soccertrack
```

Add `"videos/117092/*"` to the include list on the machine that runs the replay.

### Data prep on Colab instead

```python
!pip -q install -U huggingface_hub ijson pandas
from huggingface_hub import login; login()
!hf download atomscott/soccertrack-v2 --repo-type dataset --include "bas/117092/*" "gsr/117092/*" --local-dir /content/soccertrack
```

Then upload the `data_prep/` folder, run it against `/content/soccertrack`, and download `events.csv` before closing the tab. Keep your token out of the notebook text.

## Repo layout

```
CLAUDE.md
requirements.txt
.claude/skills/
docs/
contracts/          formats and a validator
data_prep/
models/win/  models/next/  models/shot/
tests/fixtures/events.csv
web/
data/shared/        events.csv + ATTRIBUTION.md   (committed)
data/soccertrack/   downloads                     (ignored)
jobs/               run folders                   (ignored)
```

## Contract 1: `events.csv`

One row per event, sorted by half, then time.

| Column | Type | Meaning |
| --- | --- | --- |
| `event_id` | int | 1, 2, 3 ... in order |
| `half` | 1 or 2 | |
| `time_ms` | int | From the start of that half's video |
| `frame` | int | 0-based video frame within the half, 25 fps |
| `class` | text | `Pass`, `Drive`, `Header`, `High Pass`, `Out`, `Cross`, `Throw In`, `Shot`, `Ball Player Block`, `Player Successful Tackle`, `Free Kick`, `Goal` |
| `team` | A or B | Same real team in both halves. A is the `left` team in the 1st half |
| `actor_id` | text | May be empty |
| `x_m` | float | Metres, -52.5 to 52.5. The acting team attacks +x. Empty if unknown. Clipped to the pitch |
| `y_m` | float | Metres, -34 to 34. Flipped together with `x_m`. Empty if unknown |

How `x_m` and `y_m` are made: the actor's tracked position at the event frame, mirrored (both signs) when the event's `team` field is `right`. For 13 `Out` rows the actor is on the other side. We still flip by the event's `team` field, so the position is where the ball is from that team's view. `x_m` and `y_m` are empty when there is no actor or the actor is not tracked at that frame.

## Contract 2: predictions

Each model writes `<job_dir>/predictions/<model>.json`:

```json
{"schema_version": 1, "model": "win", "predictions": [ ... ]}
```

Every entry has `event_id`, `half`, `time_ms` and means "after this event". One entry per input row, same order.

| Model | Extra fields |
| --- | --- |
| `win` | `p_a_win`, `p_draw`, `p_b_win` |
| `next` | `in_sample`, `probs`: 24 keys such as `"Pass|same"`, `"Pass|other"` |
| `shot` | `in_sample`, `team`, `p_shot`, `p_goal_estimate` |

## Contract 3: command

```bash
python -m models.<win|next|shot> <job_dir>
```

- Reads `<job_dir>/events.csv`.
- Writes to a temp file, then renames it.
- Exit 0 only when output is written. Otherwise nonzero with a message saying what to fix.

## Required tests (shared)

1. Output passes the validator in `contracts/`.
2. One output entry per input row.
3. No future: delete the last 2nd-half rows, rerun, earlier predictions are identical.
4. Empty `x_m, y_m` or `actor_id` does not crash a model.

## Data prep: what the real files show

Checked on match 117092 by streaming both `gsr` files (not assumptions). Re-check if you use another match.

| Check | Found |
| --- | --- |
| Event list key | `actions` (top level: `match_id`, `fps`, `clock`, `actions`). Labels are upper case, so `.title()` gives our 12 classes |
| `position` | A string in ms **from the start of each half's video**. The 2nd half restarts near 0 |
| Half | From `gameTime`, like `"2 - 12:30"` (minutes are not zero padded) |
| `team` | `left` or `right` is the pitch side in that half. Teams **do** swap sides in the 2nd half. A is the 1st-half `left` team, so in the 2nd half A is `right` |
| Actor to position join | Events carry `player_id` as a string and the position files as an int. 2,069 of 2,085 events have one. All 2,069 exist in that half's position file. 2,065 have a position at the event frame (99.0% of all rows) |
| Frame | The event `frame` and `image_id` (last 6 digits) are both 1-indexed and agree. Join on the raw frame, store `frame - 1` |
| Position | `bbox_pitch.x_bottom_middle`, `y_bottom_middle`, metres, origin at centre. `bbox_pitch_raw` is identical. Values sit on a grid of about 1.05 m (x) by 0.68 m (y), and exact `0.0` is an ordinary grid value. A few go slightly past the lines (13 event actors), so data prep clips them to the pitch |
| Non-player records | `supercategory` is `pitch` (skip) or `object`. Objects are only `player` and `goalkeeper` |
| Header metadata | `info.clip_stop` matches the real length in this match, so it is not provably stale. Data prep ignores it |
| Attack direction | `left` goalkeepers average x = -36 (1st half) and -39 (2nd half), and the position files are not flipped at half time. So `left` attacks +x in both halves. 24 of 25 shots and all 4 goals, flipped this way, are in the +x half |
| Goal vs Shot | A goal is its own `Goal` row. It is **not** also a `Shot` row |
| `OUT` rows | In 13 of 75 `Out` events the `team` field is the opposite side to the actor's. We keep the event's `team` and flip by it |

Stream the big files: `ijson.items(f, "annotations.item", use_float=True)`. Do not `json.load` them.

Report: rows written, rows per class, goals per team, percent with a position, rows clipped, team mismatches by class, and Shot and Goal counts per team per half. Check the goals against the video.

## Replay page

- Serve the videos and the three JSON files from `web/public/` (symlinks, ignored by git).
- Resize once for smooth playback:

```bash
ffmpeg -i 117092_panorama_1st_half.mp4 -vf scale=1920:-2 -c:v libx264 -crf 23 -an half1.mp4
```

- On video `timeupdate`, pick the last entry for that half with `time_ms <= currentTime * 1000`.
- Show credit: SoccerTrack v2, CC BY 4.0.
