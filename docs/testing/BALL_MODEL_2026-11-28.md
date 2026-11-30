# Ball detection: a ball-only detector trained on SoccerNet (2026-11-28, path selection updated 2026-11-29)

Deployed to the hosted worker on 2026-11-29 (see "Shipped to the hosted worker" below). The Windows bundle still uses the detectors described in `BALL_2026-11-23.md`.

## What was wrong

After the general detector's ball class was added (`BALL_2026-11-23.md`), the chosen ball was the real ball in 46% of labelled frames, and in 23% when the ball was against a player in the image. No detector in the pipeline had been trained on labelled footballs in match footage.

## What was trained

`deploy/modal_ball_train.py` fine-tunes a single-class detector from COCO YOLOv8m weights at 1280 px.

- **Data:** the `train` and `valid` archives of SoccerNet SN-GSR-2025 (public, tagged GPL-3.0). Every 4th frame of the 57 training clips (10,716 frames, ball labelled in 10,084) and every 12th frame of the 58 validation clips (3,654 frames, 3,392 with a ball). Frames with no labelled ball are kept as empty examples.
- **Scoring clips untouched:** the 13 clips used for scoring are from the `test` archive, which the training script never reads. Whether the archives share matches was not checked.
- **Run:** 25 epochs, about 80 minutes on an A100 for each of two variants: plain YOLOv8m, and YOLOv8m with a finer (stride 4) detection head.
- **Validation clips:** precision 0.59, recall 0.39, mAP50 0.37 at a box overlap of 0.5, which is strict for a 10 to 20 px object. The scoring below uses the centre-distance rule in `workers/video/ball_benchmark.py`.
- **Weights:** `ball-train/runs/yolov8m/best.pt` on the `laas-eval` volume, copied to `models/ball/yolov8m-best.pt` (not in git). SHA256 `169424cb6a03fa1e9e10095a143aea780fef54b7b9aabfbc5361dc0662a801a3`.

## Detector alone

`deploy/modal_ball_eval.py`, every fifth frame of the 13 clips, confidence 0.1. "Found" is the share of labelled-ball frames with a box on the ball; "top" is the share where the most confident box is on the ball; "other" is boxes per frame that are not the ball.

| Detector at 1280 | Dev found | Dev top | Dev other | Held-out found | Held-out top | Held-out other |
|---|---|---|---|---|---|---|
| Football weights | 6.8% | 5.8% | 0.8 | 6.7% | 5.3% | 1.0 |
| General YOLOv8m (in use) | 60.8% | 47.6% | 1.9 | 59.9% | 48.2% | 2.1 |
| General YOLO11x | 60.7% | 53.4% | 1.2 | 56.3% | 53.0% | 0.8 |
| **Ball-only YOLOv8m** | **77.8%** | **75.9%** | 0.4 | **74.0%** | **68.5%** | 0.9 |
| Ball-only YOLOv8m, finer head | 76.9% | 74.3% | 0.4 | 75.2% | 68.0% | 0.6 |

- The finer head is no better and a little slower, so the plain model is used.
- Running the ball-only model at 1920 px is worse than at 1280 (73.0% and 71.4% found).
- On the development clips it finds 67% of balls at a player against 43% for the general detector, and 84% against 71% in the open.
- Used together with the general detector's ball class, 81.3% (development) and 75.9% (held-out) of balls have a box.

## Whole pipeline

`deploy/modal_gsr_eval.py --person yolov8m --ball yolov8m`, all frames of the 13 clips, no change to the path selection or any threshold.

| | Dev before | Dev after | Held-out before | Held-out after |
|---|---|---|---|---|
| Chosen ball is the ball | 46.3% | **70.8%** | 45.8% | **62.0%** |
| Chosen ball is something else | 31.9% | 16.6% | 37.6% | 29.9% |
| Chosen balls that are the ball | 52.5% | 73.4% | 51.5% | 63.8% |
| Chosen right when at a player | 22.9% | 60.6% | 23.9% | 48.5% |
| Chosen right in the open | 59.2% | 76.4% | 52.1% | 65.8% |
| Processing time per 30 s clip (median) | 147 s | 208 s | 152 s | 181 s |

People are unchanged (recall 89.8%, 1.79 identities per followed player).

These figures are from before the change described in the next section. The held-out figure is carried by two of the three clips. SNGS-118 goes from 547 to 624 right of 723, SNGS-193 from 262 to 417 of 640, and SNGS-138 from 151 to 257 of 731 with 424 frames still on the wrong object.

## Bundesliga demo clip

`deploy/modal_clip_run.py --person yolo11x --ball yolov8m --label ballmodel`, then `--compare ballmodel`. The earlier run is kept on the volume.

- A ball is chosen in 681 of 750 frames, against 557 before. In 523 of the 540 frames where both runs chose a ball, it is the same place.
- Five of the six passes checked against the footage in `PASSES_2026-11-22.md` are still found with the same players and outcomes.
- The 39 m pass at 12.0 to 14.7 s (L25 to L23, not completed) is no longer found.
- A new pass at 26.9 to 28.2 s (L4 to L24, not completed) appears.
- Processing took 142 s against 97 s.

None of this had been checked against the footage at the time; the lost pass, the new pass and the frames that moved are followed up in "Bundesliga demo clip again" below.

## Using the two detectors' agreement (2026-11-29)

Of the 1,091 wrong choices on the development clips above, 921 were boxes from the general detector's ball class, which puts four to five times as many boxes on things that are not the ball as the trained detector does. When both detectors boxed the same object only the more confident box was kept, and the fact that they agreed was thrown away. On every fifth frame of the development clips, general-detector boxes on the ball were also trained-detector boxes in 378 of 436 cases; general-detector boxes not on the ball, in 9 of 2,441.

- **Agreement is kept** (`workers/video/accuracy.py`). The surviving box records which other detector found it, in `also_detected_by`.
- **A box the trained detector did not find costs more** (`workers/video/ball_path.py`, `ball-path-3`, `other_detector_cost` 0.5). It applies only when a trained ball detector is in the clip, so runs without one are unchanged.

The 13 clips were processed again to record the agreement, and the path was then chosen from those detections with the new cost:

| | Dev before | Dev after | Held-out before | Held-out after |
|---|---|---|---|---|
| Chosen ball is the ball | 70.8% | **76.1%** | 62.0% | **66.5%** |
| Chosen ball is something else | 16.6% | **4.6%** | 29.9% | **20.2%** |
| Chosen balls that are the ball | 73.4% | 90.6% | 63.8% | 74.7% |
| Chosen right when at a player | 60.6% | 64.5% | 48.5% | 50.0% |
| Chosen right in the open | 76.4% | 82.4% | 65.8% | 71.2% |

The cost was set on the development clips, where 0.4 to 0.7 score within half a point of each other. Held-out clips: SNGS-118 639 right and 5 wrong of 723, SNGS-193 451 and 76 of 640, SNGS-138 302 and 341 of 731.

**SNGS-138 is a detector failure, not a path one.** 339 of its 341 wrong choices are the trained detector's own boxes, and in 256 of them the ball has no box at all. On the worst development clip (SNGS-136, 211 right of 737) the trained detector misses the ball in most frames. No path setting fixes either.

**Tried and dropped:**

- **The other path settings.** Base cost, start cost, continuity bonus, anchor confidence, bridge time, link time and reach were each moved either way on the development clips. None changed the chosen-right figure by more than one point, so they are left as they were.
- **A cost for candidates off the pitch on the pitch map.** It lowered the development figure at every value (76.1% to 75.3% at 0.2): the calibration on these clips is several metres out, and a ball in the air maps outside the lines.
- **A cost for jumping to a far-away candidate within a second.** At 1.0 it removed the flag frames on the demo clip (below) and gave 76.4% on the development clips, but 64.9% against 66.5% on the held-out ones: it makes the path stay on a wrong object once it is on one.

Looking at the held-out clips for both the chosen setting and the jump cost means they are no longer fully unseen.

## Bundesliga demo clip again (2026-11-29)

`deploy/modal_clip_run.py --person yolo11x --ball yolov8m --label ballmodel2`, with the changes above.

- **The lost pass.** The ball path through the 39 m pass was right in the first ball-model run, and fuller than before. The receiver (L23) plays the ball straight back first time (checked in the footage, frames 362 to 376). The earlier run counted him as having the ball only because a stale box sat beside him for four frames; the new detector follows the ball away, and the pass rule saw nobody receive it.
- **First-time touches** (`workers/video/pass_estimates.py`). A ball that arrives at 6 m/s or more, turns by 60 degrees or more within 1.5 m of a player who is clearly the nearest, and leaves at 6 m/s or more, now counts as that player having it for that moment. The 39 m pass is found again, with the same players and outcome. The rule changes nothing in the run without the ball model.
- **Passes.** All six passes checked in `PASSES_2026-11-22.md` are found. The seventh, at 26.9 to 28.2 s (L4 to L24, not completed), was checked in the footage (frames 655 to 718): a player in green plays the ball across the pitch and a player in white reaches it first.
- **Ball.** Chosen in 678 of 750 frames against 557. In 520 of the 537 frames where both runs chose a ball, it is the same place.
- **Still wrong: the assistant referee's flag.** In 17 frames (674 to 680 and 716 to 725) the path leaves the ball for the yellow flag on the far touchline, which the trained detector boxes at a confidence of about 0.5. In 14 of them the earlier run chose a different box, which was the real ball in the two frames looked at (679 and 718). No pass is affected. This was already so in the first ball-model run.
- **Not checked.** The other newly chosen balls and the two frames that moved at the end of the clip.
- **Time.** 112 s against 97 s.

## Shipped to the hosted worker (2026-11-29)

`deploy/modal_app.py` bakes `models/ball/yolov8m-best.pt` into the worker image as `/models/ball.pt` when the file is present at deploy time. The web API was redeployed too, because it shares the pass and ball-path code. The local client now waits 1500 s for a cloud run, not 900 s: the worker's own limit is 1200 s and a 120 s clip needs about 740 s.

**The first deployment was worse on the demo clip, and was corrected the same day.** The demo-clip runs above used YOLO11x for people; the hosted worker uses YOLOv8m. In the hosted setup the first run with the ball model merged two real passes (the ball collected by the other goalkeeper at 20.8 s, and his clearance at 22.6 s) into one "completed" pass. With a ball model set, the detector dropped the football weights' own ball boxes altogether, and on this footage they were the only ones on the ball while the goalkeeper held and kicked it (frames 566 to 588).

- **Fix** (`workers/video/detector.py`). The football weights' ball boxes stay candidates beside the trained detector's. They cost nothing extra to compute, and the path charges them `other_detector_cost` like any box the trained detector did not find.
- **Labelled clips, all 13 processed again:** development 76.1% right and 5.2% wrong (4.6% before the fix), held-out 66.5% right and 20.4% wrong (20.2%). Processing time is unchanged (median 183 s and 186 s per clip).
- **Demo clip through the deployed worker** (run `ec6cea99318d4d1ebf466b9383050b22`, A10G, 99 s): ball chosen in 690 of 750 frames, against 583 in the same setup without the ball model. Six passes, at 2.0, 5.0, 20.7, 22.6, 25.8 and 26.9 s, each matching the footage as checked above. The flag is chosen in 7 frames, not 17.
- **The 39 m pass at 12.0 s is not found in the hosted setup,** with or without the ball model: one of its two players has no kit group there. It is listed as a ball played long.
- **Hosted runs used:** two of the day's five and the month's twenty (November now 5 of 20).

## Headgear is not the ball (2026-11-30)

Deployed to the hosted worker and the web API on 2026-11-30 (hosted run `db4a3266f930493d823219d3ea5be134`: `ball-path-4`, the same six passes; November is now at 6 of 20 hosted runs). Looking at the footage of SNGS-138, the object the trained detector follows for most of the clip is a player's white head bandage. A second one, for about 100 frames, is a spare ball lying against the advertising boards.

- **Rule** (`workers/video/ball_path.py`, `ball-path-4`). A candidate that stays in the top fifth of one tracked person's box for a second or more, while that person moves 2.5 of their own box heights or more, is dropped as `worn_on_head`. A ball held overhead for a throw-in sits in the same place on the thrower (SNGS-150 has two, 109 and 137 frames long), but the thrower moves less than one box height; the heads that were followed moved 2.1 to 8.2.
- **Labelled clips, all 13 processed again:** held-out 70.4% right and 10.1% wrong (66.5% and 20.4% before), 53.9% right at a player (50.0%), 75.1% in the open (71.2%). Development is unchanged at 76.1% right and 5.1% wrong. SNGS-138 goes from 302 right and 338 wrong to 383 and 121.
- **The rule was written from a held-out clip.** SNGS-138 is where the bandage is, so the held-out figure is no longer an unseen test of this rule. The development clips, where it changes almost nothing, only show that it does no harm.
- **Demo clip:** unchanged (689 of 750 frames, the same six passes).
- **Not fixed.** The spare ball by the boards: those frames have no pitch calibration and the camera-motion estimate drifts there, so it cannot be shown to be lying still. Heads of players who stand still are not told from a throw-in and are kept.

## Not done

- **Windows bundle and CPU fallback.** The Windows bundle does not load the new weights, and no ONNX export has been made.
- **Things the trained detector takes for a ball.** An assistant referee's flag on the demo clip, and heads and a spare ball on SNGS-138. Headgear on a moving player is now dropped by the path; the rest needs training (more footage, such objects as counter-examples).
- **The first-time-touch rule is checked on one clip.** One real pass on the demo clip and a synthetic test. Labelled passes do not exist here to score it against.
- **Extra pass.** The ball model is a second full-frame pass (about 25 ms a frame on the test GPUs), and the secondary ball search still runs when no confident ball is found.
- **Broadcast only.** The training and scoring footage is main-camera broadcast. Nothing here says how the model does on fixed wide-angle footage.
- **Licence.** The weights are trained on data tagged GPL-3.0 with Ultralytics code; neither licence was checked for commercial use.
- **First attempt wasted GPU time.** The first training attempt spent about an hour on two A100s copying loose frames from the volume before it was stopped. The data is now stored as one archive per split.

Commands:

    python -m modal run deploy/modal_ball_train.py --stage prepare
    python -m modal run --detach deploy/modal_ball_train.py --stage train
    python -m modal run deploy/modal_ball_train.py --stage fetch --variants yolov8m
    python -m modal run deploy/modal_ball_eval.py --out-dir <folder>
    python scripts/score_ball_detectors.py <folder>
    python -m modal run deploy/modal_gsr_eval.py --out-dir <folder> --label yolov8m-ballmodel --person yolov8m --ball yolov8m --sequences <clips>
