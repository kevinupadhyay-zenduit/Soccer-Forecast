# Project outline

A local web page that replays one soccer match and shows live percentages per team: win/draw/loss, next move and shot chance.

Match: SoccerTrack v2, ID 117092 (university-level, fixed panoramic camera, CC BY 4.0).

## What this is and is not

| In | Out |
| --- | --- |
| Three models over annotated events | Detecting events or players from video |
| Replay with a percentage panel | Upload, job queue, API server |
| Honest scores against baselines | Accuracy claims for other matches |
| One match | Tracking overlay and heatmap (not scheduled) |

One match has one result. No win model can be learned or checked from it. Model 1 is a formula, and Models 2 and 3 are small and tested on one half.

## Owners

| Person | Owns | Branch |
| --- | --- | --- |
| Sukhman | Shared setup, `data_prep/`, Model 3 | `feat/model-shot` |
| Kevin | Model 2 | `feat/model-next` |
| Aryan | Model 1, replay page | `feat/model-win` |

This split is a proposal until all three agree.

## Phase 0: decide (before Nov 30)

- [ ] Team agrees to move from basketball to soccer.
- [ ] Team accepts that tracking, heatmap and upload are not scheduled.
- [ ] Team confirms the owner split.
- [ ] Sukhman creates a Hugging Face account and accepts the dataset conditions.

Done when: all four are ticked. If soccer is rejected, stop here.

## Phase 1: shared setup (Nov 30 to Dec 1)

| Step | Who |
| --- | --- |
| Download `bas/` and `gsr/` for 117092 (about 5.4 GB), videos later | Sukhman |
| Run the setup prompt in Claude Code | Sukhman |
| Inspect real files and answer the open questions in `CLAUDE.md` | Sukhman |
| Review `contracts/` and the prediction formats | Aryan |
| Review the fake fixture: goals for both teams, both halves, a missing position | Kevin |
| Merge to `main`, then everyone branches | All |

Done when, on a fresh clone:

- `pytest` passes.
- `data/shared/events.csv` exists with its join rate reported.
- Spot check: 10 events across both halves match the video (time, team, rough position).

Risk: the join between events and positions fails. Fallback: ship `events.csv` with empty `x_m, y_m` so Models 1 and 2 can start, and fix the join before Model 3.

## Phase 2: build models (Dec 2 to Dec 4)

Each person follows their own guide and works only in their folder.

| Model | Guide | First thing that works |
| --- | --- | --- |
| 1. Win chance | `docs/MODEL_1_WIN.md` | Formula passes its five checks |
| 2. Next move | `docs/MODEL_2_NEXT_MOVE.md` | Baseline writes `next.json`, then the real model |
| 3. Shot chance | `docs/MODEL_3_SCORING.md` | Base rate writes `shot.json`, then regression |

Done when: each model passes tests on the fake fixture, then runs on the real `events.csv`.

Write the output file before improving the model. A weak model with valid output can be merged.

## Phase 3: merge into replay (Dec 7 to Dec 8)

- Merge the three branches into `main` through pull requests, one at a time.
- Replay page loads the video and the three JSON files.
- At video time `t`, show the latest prediction with `time_ms <= t` for the current half.
- Label the 1st half "training half" for Models 2 and 3.

Done when: percentages change at the right moment for 5 checked events per half, including every goal.

## Phase 4: full match test and demo (Dec 9 to Dec 11)

- Run both halves from a clean clone.
- Report 2nd-half scores next to baselines, even if the baseline wins.
- Record a short demo and write a README: setup, what each number means, limits, data credit.

Done when: a teammate can run it from the README without help.

## Phase 5: later, only if wanted

- Train on the Wyscout public dataset (about 1,900 matches) and keep 117092 as the demo. Event labels need mapping, and pro matches may not behave like university ones.
- Bring back tracking overlay and heatmap.

## Risks

| Risk | Response |
| --- | --- |
| Setup slips and blocks all three | Build against the fake fixture |
| Models 2 and 3 do not beat baselines | Likely with one match; show the baseline and say so |
| Browser cannot play the large video | Make a 1920-wide H.264 copy with FFmpeg |
| Nine working days is tight | Cut order: shot-share option, replay styling, Model 3 goal estimate |
