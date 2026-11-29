# Receipts

Every file on this branch is a prediction (or its graded result) from the Luka Stat Agent,
published by `luka/public/export.py` on `main`. Files are created once and never edited:

- `games/<game_id>/pregame-m2.json`, `pregame-m3.json`: one per model, published before tip-off
  (`"late": true` marks one that wasn't)
- `games/<game_id>/pregame-*.json.ots`: an OpenTimestamps proof of that exact file
- `games/<game_id>/result.json`: the graded result, after the game
- `index.json`: game ids, tip-off times and file paths only

Not affiliated with Luka Dončić or the NBA.
