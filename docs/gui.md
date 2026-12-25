# Browser interface

Start it with `uv run tmotion gui`. **Matches** are long videos from a camera beside the court. **Swings** are
short videos of one stroke, filmed from the front.

## Match screens

```
Sessions            New session           Mark the court             Analysing
+--------------+    +---------------+     +--------------+------+    +----------------+
| rally   Open |    | Video         |     |              | zoom |    | Finding players|
| final   Mark | -> | Name          | ->  |   picture    | error| -> | ####-----  38% |
| [New]        |    | Players, hands|     |              | plan |    | [Cancel]       |
+--------------+    +---------------+     +--------------+------+    +----------------+
                                                                             |
                     Dashboard                                               v
                     +----------------------------------------+
                     | rallies, typical, longest, ball in play|
                     +--------------------------+-------------+
                     | video                    | map from    |
                     | play, speed              | above: live |
                     | previous and next rally  | heat, shots |
                     | one timeline per player  |             |
                     | "Players changed ends"   | who to show |
                     +--------------------------+-------------+
                     | shots, movement, zones   |
                     | shots, rally by rally    |
                     +--------------------------+
```

The ball is drawn on the video with its path in the last half second, and can be switched off.

Unknown data is always visible: a timeline is empty where a player was lost and pale where the position is
an estimate, and the map says so. The ball isn't drawn while it is unknown.
With a low camera, a pale oval around each player shows how far off the position can be.

A match that was analysed before a number existed offers to be analysed again, which takes seconds when the
slow steps are saved.

Marks on a timeline are shots, and the dark bars below are rallies. Zoom in to 10 minutes, one minute or 10 seconds.
A strip then shows the whole video, and a click on it goes there. Marks are left out when they would touch each other.

"Correct shots" puts the list of rallies beside the video, to change, remove or add shots and landings. See
[shots.md](shots.md#corrections-by-hand).
"This rally is right", below the shots of a rally, marks it as checked. The app then shows how accurate the program is.

Open a rally in the list, and click a time to see that shot. "Export" has all the files. The app warns when the camera moved.

## Swing screens

- **Swings** lists every swing. Tick two of them to compare, or delete one with all its files.
- **One swing** shows the skeleton on the video, the racket-hand speed, the four key moments, the
  measurements and the tips. A wrong stroke or racket arm can be corrected here.
  The app finds the racket arm itself, and asks when it isn't sure.
- **Compare** plays two swings side by side, lined up at peak hand speed or at the contact of a serve, with the difference in each
  measurement. Both have to be the same stroke for that.
- **Progress** shows each measurement of one player and stroke over the days, with the expert range behind it. The line
  follows the middle value of each day, because one swing says little.

Forehands, one- and two-handed backhands and serves each have their own measurements and expert ranges.
Without a trained model (see the README), the user picks the stroke, and there are no expert ranges or tips.
The wording of the tips is a draft that no coach has checked.

## Decisions

**A local web page instead of Streamlit.** Streamlit runs the whole script again on every action. That
doesn't suit clicking precise points, or a map that follows a video frame by frame. The page is plain
JavaScript without a build step, and the server is Starlette, which Streamlit already brings along.

**On this computer only.** The server listens on `127.0.0.1`, and refuses requests that come from other
websites. There are no accounts. Putting it on a network needs both logins and a review of the uploads.

**Folders instead of a database.** Each match is a folder in `data/sessions/` and each swing one in
`data/swings/`, which Git ignores. The status follows from the files, so it is right even after a crash.
`gui/sessions.py` and `gui/swings.py` list the files, and `gui/items.py` holds what they share.

**Measurements are stored, judgements aren't.** Expert ranges and tips come from the trained model when
someone looks. A better model therefore improves old swings too.

**Analysis code stays separate.** `gui/` calls `calibrate`, `analyze_match`, `SwingAnalyzer` and
`write_preview`, and nothing else in the package imports `gui/`.

**One analysis at a time**, because each one uses every core. The found people are saved, so changing ends
or trying again after that takes seconds.

**A copy of the video only when needed.** Browsers can't play every format. `plays_anywhere` recognizes H.264 in 8 bits
of up to 1920 pixels that starts at once and is quick to jump in. `preview.mp4` is then a second name for the imported
file and takes no space. Anything else, such as HEVC from a phone, is copied. The copy has the same frame timing as
the analysis, which keeps the map in sync.

## Not there yet

- A filter by stroke on the shot map.
- Swings taken from a match video by themselves. For now, cut out one swing and import it.
- The exported files say "Player 1" and "Player 2" instead of the names.
