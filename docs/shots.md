# Shots, bounces and rallies

`rally.py` turns the ball's path into hits and bounces. `tmotion court` writes `match.court.shots.csv` and
`match.court.bounces.csv`, and the app shows a shot map and a list of shots.

## How it works

1. **Find sharp turns.** A flying ball follows a smooth curve, so a sudden change of speed is a hit, a bounce or
   a mistake in the path.
2. **Tell them apart.** A bounce sends the ball up and keeps its direction. A hit happens within a player's
   reach and sends the ball to the other side.
3. **Choose the whole series at once.** Players take turns, and the ball rarely bounces twice. When a ball
   bounced on both sides in a row, someone must have hit it in between, so that hit is added.
4. **Place the bounce.** The ball touches the ground, so the court calibration gives its place.
5. **Name the stroke** from the side of the body on which the ball was hit, and how high. This needs the right
   playing hand for each player. The trained stroke model isn't used, because it only knows swings from the front.

Three seconds without a hit or bounce end a rally. A ball that stays at one end isn't a rally.

A bounce on the side of the player who hit the ball isn't counted as where the shot landed.

## Corrections by hand

In the app, "Correct shots" changes the player, stroke or call of a shot, removes it, or adds a missing shot or landing.
Rallies, numbers, map and exported files follow at once, in less than two seconds for a match of one hour.

`corrections.py` keeps them in `<video>.court.fixes.json`, apart from what was found. They are applied to the hits and
bounces before shots and rallies are made from them, in the app and in `tmotion court`.

- **A correction is a full statement**, such as "player 2 hit a forehand at 3.4 s". It replaces the nearest hit within 0.2
  seconds, or adds one. So it survives a new analysis, a new court marking, and a hit that isn't found again.
- **Undo** takes back the last step. The file keeps all of them in order.
- **As labels:** `shots.csv` and `bounces.csv` say what was corrected, and `bounces.csv` has the place in the picture. A shot without a correction
  only means that nobody changed it, not that someone checked it.

### Checked rallies

"This rally is right" says that every shot and landing in a rally is right and none is missing. Its whole content is
then saved as corrections, so it stays the truth when a better version of the program finds something else there.

`accuracy.py` compares what the program found by itself with these rallies: shots and landings that were missed or made up, the player, the
stroke, and in or out. The app shows it for each match, and for all matches together on the first page. `tmotion court`
prints it, and it is saved in `<video>.court.accuracy.json`.

- **Range:** 95% (Wilson), as if every shot were independent. Shots of the same match are alike, so the real range is wider.
- **Which rallies:** check them in order or at random. Only checking the ones that look good makes the program look better.
- **What it misses:** a rally that the program missed completely only counts after you add its shots. One that it made up doesn't
  count at all once its shots are removed.
- **New version:** the numbers of a match change when it is analysed again.

## Match numbers

`kpis.py` turns shots, bounces and positions into `match.court.kpis.json`. The limits below are in `KpiConfig`.

| Number | Meaning |
|---|---|
| Typical rally | The middle value of shots and seconds over all rallies. Shots that weren't found are missing |
| Ball in play | From the first to the last hit or bounce of each rally, as a share of the video |
| Landed in | Of the shots that were clearly in or out. Serves have their own row |
| Deep shots, typical landing | A deep shot lands within 3 m of the baseline. Shots that are out are left out |
| Cross-court, down the line, middle | From where the player stood to where the ball landed. The middle third is "middle". A shot to a side by someone standing in the middle has no name |
| Typical hitting position | The middle distance behind or inside the baseline when hitting |
| Back near the middle | Within 1.5 m of the middle line when the opponent hits next |
| Sprints | Faster than 15 km/h for a second |
| Top speed | The highest speed held for one second. Half a second gave 34 km/h for a run of about 27 km/h |

Nobody has checked these numbers against a match counted by hand. They inherit every shot, bounce and stroke
name that is wrong or missing, so they mean little for a few rallies.

## "In", "out" and "unclear"

This is an estimate and not a line call. It uses the singles court. It says "unclear" when a line is closer than
twice the possible error.

A serve must land in the box diagonally across the net. The side follows from where the server stood. Within 0.4 m of
the middle that is unsure, and then both boxes count. The clips hold only one serve whose bounce was seen, so this was
mostly tested on made-up serves. A serve into the net isn't recognized, and a missed first shot hides a serve.

## How well it works

**Real video:** six professional broadcast clips, 36 seconds in all, with every hit and bounce labelled by eye.

| | Really happened | Found | False |
|---|---|---|---|
| Bounces | 19 | 15 | 1 |
| Hits | 25 | 24 | 1 |

Of the 19 correct hits that got a stroke name, 18 names were right. Five others got no name. **These numbers
are optimistic**: the rules were made while looking at the same clips. Nobody measured where the balls really
landed, so the error on the map is only known from simulation.

**Simulated rallies**, 12 for each view, with gravity, air drag, noise and lost frames. The rules weren't tuned on
them, except that they showed the need for step 3.

| Camera | Bounces found | Hits found | False hits | Bounce off by, near half | Far half |
|---|---|---|---|---|---|
| Corner, 1.5 m, 60 fps | 72 of 72 | 58 of 60 | 3 | 0.14 m | 0.27 m |
| Corner, 3 m, 60 fps | 72 of 72 | 58 of 60 | 4 | 0.12 m | 0.12 m |
| Corner, 3 m, 30 fps | 70 of 72 | 57 of 60 | 4 | 0.11 m | 0.15 m |
| Corner, 5 m, 60 fps | 72 of 72 | 57 of 60 | 4 | 0.09 m | 0.09 m |
| Behind, 9 m, 60 fps | 72 of 72 | 56 of 60 | 6 | 0.04 m | 0.06 m |
| Behind, 9 m, 30 fps | 71 of 72 | 48 of 60 | 13 | 0.04 m | 0.05 m |

"Off by" is the middle value. The simulation is kinder than a real court: the net never hides the ball, and the ball
never disappears behind a player.

## Limits

- **Singles only**, like the tracking of players.
- **Bounces are missed** when the ball is lost at that moment, mostly behind a player or the net.
- **A smash can be named forehand.**
- **Balls into the net** aren't recognized as such.
- **The first shot of a rally** is only called a serve when it was hit above the head, and from at most 2 m inside
  the baseline.

## When the camera moves

`steady.py` compares one picture per second with the first one. If most of the picture shifted by more than
0.4% of its height, the app says when, and how far off positions are after that. It found an added shift of 12
pixels in all six clips and gave no false alarm in the five where the camera stood still. In the sixth, the TV
camera really turned.
