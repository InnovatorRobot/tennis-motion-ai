# Match screens

Start them with `uv run tmotion gui`. Single swings are still in `uv run tmotion app`.

## Screens

```
Sessions            New session           Mark the court             Analysing
+--------------+    +---------------+     +--------------+------+    +----------------+
| rally   Open |    | Video         |     |              | zoom |    | Finding players|
| final   Mark | -> | Name          | ->  |   picture    | error| -> | ####-----  38% |
| [New]        |    | Players, hands|     |              | plan |    | [Cancel]       |
+--------------+    +---------------+     +--------------+------+    +----------------+
                                                                             |
                     Dashboard                                               v
                     +--------------------------+-------------+
                     | video                    | map from    |
                     | play, speed              | above, live |
                     | one timeline per player  | or heatmap  |
                     | "Players changed ends"   | who to show |
                     +--------------------------+-------------+
                     | distance, speed, zones   |
                     +--------------------------+
```

Unknown data is always visible: a timeline is empty where a player was lost and pale where the position is
an estimate, and the map says so.

## Decisions

**A local web page instead of Streamlit.** Streamlit runs the whole script again on every action. That
doesn't suit clicking precise points, or a map that follows a video frame by frame. The page is plain
JavaScript without a build step, and the server is Starlette, which Streamlit already brings along.

**On this computer only.** The server listens on `127.0.0.1`, and refuses requests that come from other
websites. There are no accounts. Putting it on a network needs both logins and a review of the uploads.

**Folders instead of a database.** Each session is a folder in `data/sessions/`, which Git ignores. Its
status follows from the files in it, so it is right even after a crash. `gui/sessions.py` lists the files.

**Analysis code stays separate.** `gui/` calls `calibrate`, `analyze_match` and `write_preview`, and nothing
else in the package imports `gui/`.

**One analysis at a time**, because each one uses every core. The found people are saved, so changing ends
or trying again after that takes seconds.

**A preview copy of the video.** Browsers can't play every format. The copy also has the same frame timing
as the analysis, which keeps the map in sync.

## Not there yet

- Shots, bounces and a filter by stroke. They need ball tracking first.
- Swing review and progress between sessions. The racket hand is stored for this, but isn't used yet.
- The exported files say "Player 1" and "Player 2" instead of the names.
