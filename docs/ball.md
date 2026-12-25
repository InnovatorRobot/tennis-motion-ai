# Ball tracking

`ball/` finds the ball in every picture of a match video. `tmotion court` writes `match.court.ball.csv`, and
the app draws the ball on the video.

## How it works

1. **Leave out repeats** (`repeats.py`). Television video often shows every sixth picture twice, which would
   make the ball stutter.
2. **Find spots** (`moving_spots.py`). The camera stands still, so a flying ball is a small spot that is
   brighter than the same place shortly before and after. Arms, rackets and shoes give spots too.
3. **Link them** (`path.py`). A ball follows a smooth curve between hits and bounces, travels fast and is mostly
   alone. The series of curves that explains the most pictures wins.
4. **Fill gaps** of up to 0.2 seconds, marked as `filled`. Longer gaps stay `unknown`.

The spots are saved in `match.court.ball.npz`, so changing the linking doesn't need the video again. If you
change the *code* that finds the spots, delete that file.

## How well it works

Checked by eye on 284 pictures from six professional broadcast clips: hard courts, indoor courts and clay. A
position counts as right when it is on the ball. The ball was in play in 278 of them. 95% intervals are in
brackets.

| | Reported positions that are right | Balls found |
|---|---|---|
| Everything | 93% (89 to 96) | 82% (77 to 86) |
| Half near the camera | 86% (75 to 93) | 71% (60 to 81) |
| Far half | 95% (91 to 97) | 86% (80 to 90) |
| TrackNet, for comparison | 93% (87 to 96) | 38% (33 to 44) |

**These numbers are optimistic.** The method was tuned on the same clips, because there is no separate test set
yet. Pictures from one clip are also alike, so the real uncertainty is larger than the intervals say. The halves
are split at the net *in the picture*, so a high ball on the near side can count as far.

Most mistakes are around a hit, where the player or the racket hides the ball.

## Limits

- **The camera must stand still.** In the clip where the TV camera turned, the ball was lost during the turn.
- **No place on the court.** One camera can't tell how high a ball is. Only at a bounce is the height known.
  See [shots.md](shots.md).
- **A nearly still ball is missed**, for example after a very soft touch.
- **One ball at a time.** A ball that rolls or is thrown between points can be followed as well.
- **Not tested on amateur video**, at night, or with a camera lower than on television.

## Why not a trained model

| Tracker | Code licence | Weights | Result |
|---|---|---|---|
| Moving spots (this one) | Part of this project | None needed | 40 to 80 pictures per second on 4 CPU cores |
| [TrackNet by ArtLabss](https://github.com/ArtLabss/tennis-tracking) | Unlicense | In the repository | About 5 per second. Good on one blue court, found almost nothing on clay |
| [WASB](https://github.com/nttcom/WASB-SBDT) | MIT | Google Drive | Not tried, the weights couldn't be downloaded here. Its [paper](https://arxiv.org/abs/2311.05237) reports better results than TrackNet |
| [TrackNet by yastrebksv](https://github.com/yastrebksv/TrackNet) | None stated | Google Drive | Not usable without a licence |

The licence of the code doesn't always cover the videos that a model was trained on. WASB is the first one to
try if amateur video turns out too hard. Add it as another `BallDetector`: the linking stays the same.
