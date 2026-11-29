Run after the shared setup is finished and committed. Paste into Claude Code from the project root. It deletes raw JSON at the end.

```text
Read CLAUDE.md, docs/ARCHITECTURE.md and data_prep/. Create one events CSV per match for these six: 117092, 118575, 118576, 118577, 118578, 128058. When done, delete the raw match JSON as described in Step 5.

Rules:
- Only change data_prep/, contracts/, tests/, data/shared/, .gitignore and docs/ARCHITECTURE.md. Do not build or change any model.
- Never read ball/. Never download data.
- Never edit raw data files. Delete them only as described in Step 5, which overrides the CLAUDE.md rule for those files.
- Tests must use small fake inputs, never the raw files.
- Do not commit until I say so.

Step 1, check files:
- A match needs bas/<id>/<id>_12_class_events.json, gsr/<id>/<id>_1st.json and <id>_2nd.json under data/soccertrack/.
- If any are loose in the project root, move them there. Prove with git check-ignore -v that all raw files are ignored.
- Process every match that has all three files. List the others and skip them.

Step 2, make data_prep work per match:
- Take a match id as input and write data/shared/matches/<id>.csv with the same columns as events.csv. No new columns.
- Use the same conversion as 117092: team A is the 1st-half left side, join on the raw 1-indexed frame, store frame - 1, flip so the event team attacks +x, clip to the pitch.
- Process one match at a time and stream the gsr files.

Step 3, do not assume the other matches behave like 117092. For each one, check:
- event list key, and that half is only 1 or 2
- position restarts at the start of each half
- teams swap sides at half time and no player changes side within a half
- the left goalkeeper averages x < 0 in both halves, and most shot and goal actors have x > 0 after flipping
- event frame matches position at 25 fps
- actor join rate and percent of rows with a position
- whether any Goal also has a same-team Shot within 5 seconds before it
- any class label outside the 12 in the contract
If a check fails, or fewer than 95% of rows get a position, do not write that match's CSV. Show me the evidence and continue with the others.

Step 4, verify:
- data/shared/matches/117092.csv must be identical to data/shared/events.csv. Keep events.csv. If the 117092 raw files are already gone, copy events.csv.
- Run the validator on every CSV and run python -m pytest.
- Add the match ids to data/shared/ATTRIBUTION.md and document the matches/ folder in docs/ARCHITECTURE.md.
- Report one table per match: rows per half, position %, rows clipped, goals A and B, Shot + Goal per team per half, and pass or fail for each check.
- Report goals / (shots + goals) across all passing matches. Do not change GOAL_PER_SHOT.

Step 5, delete raw JSON:
- Only after Step 4 passes. Delete a match's three JSON files only if all its checks passed, its CSV passed the validator, and the CSV row count equals the number of events in its source file.
- Delete only these exact paths: data/soccertrack/bas/<id>/<id>_12_class_events.json, data/soccertrack/gsr/<id>/<id>_1st.json, data/soccertrack/gsr/<id>/<id>_2nd.json.
- No wildcards, no recursive delete. Never delete any other JSON, such as prediction files or package files.
- Keep all files for failed matches.
- Run python -m pytest again, then list what was deleted, what was kept and why, and the space freed.
```