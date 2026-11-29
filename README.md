# Soccer Match Analysis

Three small models show live percentages over one replayed match (SoccerTrack v2, match 117092): win chance, next move and shot chance. "Live" means replaying annotated events in time order, not detecting them from video. One match cannot show that any model works on other matches.

Read `CLAUDE.md` and `docs/` first. File formats are in `docs/ARCHITECTURE.md`, and each model has its own `docs/MODEL_*.md`.

## Requirements

**Python 3.11 or newer is required.** Free libraries only, pinned in `requirements.txt`. It runs on a laptop CPU.

## Quickstart (model builders)

`data/shared/events.csv` is committed, so you do not need the 5.4 GB of raw data.

```bash
git clone https://github.com/sbalagan22/Soccer-Forecast.git && cd Soccer-Forecast
python3.12 -m venv .venv && source .venv/bin/activate   # any Python 3.11+
pip install -r requirements.txt
python -m pytest
```

Tests use the made-up `tests/fixtures/events.csv`. The shared model tests skip a model until it is built.

Work on your own branch and only in your own folder:

| Model | Folder | Branch |
| --- | --- | --- |
| Win chance | `models/win/` | `feat/model-win` |
| Next move | `models/next/` | `feat/model-next` |
| Shot chance | `models/shot/` | `feat/model-shot` |

Run a model on a job folder that holds an `events.csv`:

```bash
mkdir -p jobs/demo && cp data/shared/events.csv jobs/demo/
python -m models.shot jobs/demo      # today: exits 1 with "not built yet"
```

Each model writes `jobs/demo/predictions/<model>.json`. `contracts/` holds the validator for `events.csv` and the three prediction formats.

## Rebuilding `events.csv` (data prep only)

Needs `bas/117092/` and `gsr/117092/` from the dataset (accept its conditions on Hugging Face first):

```bash
hf auth login
hf download atomscott/soccertrack-v2 --repo-type dataset \
  --include "bas/117092/*" "gsr/117092/*" --local-dir data/soccertrack
python -m data_prep      # writes data/shared/events.csv and ATTRIBUTION.md, prints a report
```

Never edit `events.csv` by hand, and never commit anything under `data/soccertrack/`.

## Limits

- One match. Models 2 and 3 are fitted on the 1st half and scored on the 2nd.
- Win chance uses assumed goal rates, not validated.
- `GOAL_PER_SHOT` (44/310) assumes a goal is not also a shot row. We verified that only on our match.

## Data credit

SoccerTrack v2, CC BY 4.0. See `data/shared/ATTRIBUTION.md`.
