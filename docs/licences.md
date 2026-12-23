# Licences

What the project uses, under which terms, and what still has to be decided. Checked on 23 December 2026 by
reading the linked files. This isn't legal advice: ask a lawyer before selling anything.

## In short

- **Private use and experiments** are fine as things are.
- **A closed-source product** can't use the YOLO11 model without a paid licence. MediaPipe is built in as a
  replacement for single swings, see below. Matches also need another way to find people.
- **Models trained on THETIS shouldn't go into a product** until its authors have agreed.

## In use now

| Part | Terms | What it means |
|---|---|---|
| Code of this repository | None chosen yet | Everyone can read it, nobody else may reuse it |
| [YOLO11 pose model](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | AGPL-3.0, or a [paid licence](https://www.ultralytics.com/license) | Ultralytics says that this covers its trained models too, and that a project using them must be open under AGPL-3.0 or have the paid licence. Downloaded on first use, not part of this repository |
| [THETIS](https://github.com/THETIS-dataset/dataset) videos | None stated. The README only asks for a citation | No permission to share or sell. Never publish the videos, skeletons, or models trained on them |
| MediaPipe Pose, if chosen | Apache-2.0 | Fine for any use. Keep the notice. Downloaded on first use |
| Trained models and expert ranges (`artifacts/`) | Follow from THETIS and the pose model | Local only |
| Ball tracking, court, shots and bounces | Own code, no trained model | No terms from others |
| Python packages | MIT, BSD or Apache-2.0 | Fine for any use. Keep their notices |
| The ffmpeg program inside `imageio-ffmpeg` | GPL | Runs as a separate program. Look at this again before shipping an installer |

## Pose models that could replace YOLO11

| Model | Code | Weights | Trained on | Fits this project? |
|---|---|---|---|---|
| [MediaPipe Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) | Apache-2.0 | Apache-2.0 in its [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) | Not named in detail | **Built in for swings**, as `mediapipe`. Meant for one person close to the camera |
| [MoveNet](https://storage.googleapis.com/movenet/MoveNet.SinglePose%20Model%20Card.pdf) | Apache-2.0 | Apache-2.0 in its model card | COCO, and pictures from YouTube fitness videos | One person, 1 to 2 metres away. Couldn't be downloaded here, so not tried |
| [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 | No separate terms found | The best ones: 7 datasets, among them AI Challenger, MPII and Halpe | Check the terms of each dataset first. Not tried |
| [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | Apache-2.0 | No separate terms found | Depends on the version | Heavy without a graphics card. Not tried |

Be careful with versions trained on [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) or
[Human-Art](https://github.com/IDEA-Research/HumanArt): both datasets are for non-commercial use only.
Whether the terms of training pictures also bind a model is an open legal question.

**MediaPipe against YOLO11n** on all 825 THETIS clips, with the same settings after that:

| | YOLO11n | MediaPipe full |
|---|---|---|
| Stroke recognized, players not seen in training | 98.1% | 98.6% |
| Racket hand found from one swing | 94.3% | 96.1% |
| One- or two-handed backhand | 97.3% | 98.2% |
| Clips that couldn't be used | 0 | 0 |

The difference of +0.6 points in the first row can be chance (95% interval -0.7 to +1.7). The project runs the
model files directly, without Google's `mediapipe` package, which can send usage reports.

This says nothing about matches, where players are small and there are two of them. That needs a model that finds
people first. [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) has Apache-2.0 code and would be the first
one to try. It has not been tested here.

## Ball models

None is used. [ball.md](ball.md) compares them. [WASB](https://github.com/nttcom/WASB-SBDT) has MIT code, but
the terms of the videos that it learned from still need checking.

## Before adding a dataset or model

1. Find the terms of the code, the weights and the training data. These are three different things.
2. If no terms are stated, you have no permission. Ask the authors.
3. Note "non-commercial" clauses, such as the CC BY-NC 4.0 of CalTennis.
4. Add a row here in the same commit.

## Open decisions

1. **A licence for this repository.** Decided on 23 December 2026: none for now. The options for later:
   - *AGPL-3.0*: everyone may use it, and must share their changes, also when they offer it as a service. This
     fits YOLO11 as it is used now.
   - *Apache-2.0 or MIT*: everyone may do nearly anything with the code, also in closed products. Users of
     YOLO11 are still bound by its terms.
   - *None, as now*: keeps every option open for a product. Nobody can contribute easily.
2. **THETIS:** ask the authors whether trained models may be used in a product, or record own players, with
   their written consent.
3. **YOLO11 in matches:** pay, publish under AGPL-3.0, or replace it there too.
