# How to film a match with an iPhone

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

On 4 CPU cores, one minute of 1080p play takes about 4 to 5 minutes in the app, of which up to one makes a copy
that every browser can play. A minute between rallies takes about 2, because players are searched less often then.
This is estimated from clips of 4 to 24 seconds, in which the pause was made by erasing the ball. 4K takes
longer, and wasn't measured again since the analysis changed.

## What was tested

- **File formats:** made-up files with the properties of iPhone video: HEVC, HDR, a turned picture, 4K, and a
  frame rate that drops from 60 to 30. The ball's path stayed nearly the same as in the original video.
- **Low view from a corner:** only in simulation. There, the far player was typically 0.3 m off at 1.5 m height and
  0.2 m at 3 m. This is optimistic: the net didn't hide any feet, and no feet were lifted.
- **Not tested:** a real recording from an iPhone.
