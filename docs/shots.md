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

## "In", "out" and "unclear"

This is an estimate and not a line call. It uses the singles court. It says "unclear" when a line is closer than
twice the possible error. Service boxes aren't checked, so a serve that is long can count as in.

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
- **The first shot of a rally** is only called a serve when it was hit above the head.

## When the camera moves

`steady.py` compares one picture per second with the first one. If most of the picture shifted by more than
0.4% of its height, the app says when, and how far off positions are after that. It found an added shift of 12
pixels in all six clips and gave no false alarm in the five where the camera stood still. In the sixth, the TV
camera really turned.
