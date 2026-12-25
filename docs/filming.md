# How to film a match with an iPhone

This is about tennis. [Badminton](#badminton) is at the end.

## Where to put the phone

**As high as you can, at least 3 m**, for example on a clamp at the top of the fence. Behind the middle of the
baseline is best, and a corner works too. The whole court should be in the picture.

Height matters most. A low camera looks at the far half through the net:

| Phone height | Far ground seen above the net | Far player's position can be off by |
|---|---|---|
| 1.5 m | None | 0.9 m |
| 2 m | None | 0.7 m |
| 3 m | From 7 m behind the net | 0.5 m |
| 4 m | From 4 m behind the net | 0.4 m |
| 5 m | From 3 m behind the net | 0.3 m |

This is for a corner, 3 m behind the baseline and 2 m beside the court. After marking the court, the app shows
the height and warns when the camera is too low or misses part of the near side.

## Settings

| Setting | Choose | Why |
|---|---|---|
| Direction | Sideways | The court is wide |
| Lens | 0.5x | At 1x, the near corners fall outside the picture |
| Resolution | 4K, or 1080p to save space and time | At the far end the ball is about 2 pixels wide in 1080p |
| Frame rate | 60 | The ball moves less between two pictures |
| Enhanced Stabilization | Off | It shifts the picture, so the court marks stop fitting |
| HDR | Either | Both work |

Don't zoom or touch the phone while it records. The app warns you when it moved. A fence that
shakes in the wind disturbs the ball tracking too.

Import the original file, not one that was sent through a messaging app, because those make it smaller.

## Computing time

On 4 CPU cores, one minute of play at 60 pictures per second takes about 2 to 2.5 minutes in the app in 1080p, and 4
to 5.5 in 4K. Time between rallies takes less, because the joints aren't needed then. On an iPhone, "Most Compatible"
under Settings > Camera > Formats saves a little: browsers can play that format, so the app needs no copy in 1080p.
This is estimated from clips of 5 to 24 seconds, in which the pause was made by erasing the
ball. If waiting matters more than the ball at the far end, film in 1080p.

## What was tested

- **File formats:** made-up files with the properties of iPhone video: HEVC, HDR, a turned picture, 4K, and a
  frame rate that drops from 60 to 30. The ball's path stayed nearly the same as in the original video.
- **Low view from a corner:** only in simulation. There, the far player was typically 0.3 m off at 1.5 m height and
  0.2 m at 3 m. This is optimistic: the net didn't hide any feet, and no feet were lifted.
- **Not tested:** a real recording from an iPhone.

## Finding the court lines

The app looks for the lines when you open "Mark the court". Check that the yellow lines cover the real ones.

| Tried on | Found | Difference |
|---|---|---|
| 6 television clips, hard court and clay | 6 of 6 | Typically 3 to 7 cm from points marked by hand |
| 20 simulated corner views, 1.5 to 4.5 m high | 20 of 20 | Near half at most 9 cm in 19 of them, 28 cm in one. Far half up to 1.1 m |
| 36 harder simulated views: faded lines, shadows, a second court, 1x lens | 35 of 36 | Near half at most 15 cm |
| 6 simulated views and 6 gym videos without a tennis court | None, as it should be | |

It hasn't been tried on a real phone recording yet. White lines of other sports on the same court could mislead it.

## Badminton

The settings above apply too. Put the phone at least 3 m high if you can, for example on a balcony, and leave all of the
court in the picture. The app measures only the players, so the frame rate matters less than for tennis.

| Phone height | Far player's position can be off by |
|---|---|
| 1.5 m | 0.6 m |
| 2 m | 0.4 m |
| 3 m | 0.3 m |

This is estimated for a corner, 2.5 m behind the back line and 1 m beside the court. A player who jumps seems to be
further from the camera for that moment.

The app looks for white and yellow lines. If the court has another colour, mark the points yourself.

| Tried on | Found | Largest error |
|---|---|---|
| 24 simulated views, 1.5 to 4.5 m high, white and yellow lines | 24 of 24 | 6 cm |
| 24 simulated views with the lines of a volleyball court, half of them also with a second badminton court | 24 of 24 | 10 cm in 23 of them, 29 cm in one |

**It has never been tried on a real badminton recording.** People who walk between two courts could be mistaken for a player.
