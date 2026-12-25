# Mario Kart Item Box Detection

Counts the item boxes a player picks up in gameplay videos of Mario Kart World, using HOG features, a linear SVM and a sliding window with OpenCV and scikit-learn. The classifier is trained on samples that the script draws itself, so no frame is labeled by hand.

![Two pickups in slow motion](media/demo.gif)

A box counts as picked up when the player's kart drives through it and it shatters. Two boxes stacked on top of each other count as two. For each video the script counts the boxes the player picked up, then reports the mean absolute error (MAE) against the expected counts.

In the animation the blue lines are the lane ahead of the kart, green boxes are the signs found in it, the yellow box is the area above the kart, and the red box is the sign that starts a pickup.

## How it works

The boxes change color all the time and are seen from many angles, but every box carries the same "?" sign. The game also shows a "?" above the kart for a few frames right after a pickup. One classifier finds both signs.

1. **Crop** the track ahead of the kart (880x552 px of the 1280x720 frame), convert it to grayscale and shrink it 4 times to 220x138 px.
2. **Draw a training set.** Random 32x40 px patches of the videos are the background class. The same patches with a drawn "?" are the sign class.
3. **Train** a linear SVM on the HOG descriptors of the samples.
4. **Watch the area above the kart.** In every frame the window slides over it. A window with a score of 0.5 or more means that a "?" has popped up, so the kart has just picked up a box.
5. **Look back.** The 4 frames before the sign still show the boxes. In each of them the window slides over the lane ahead of the kart.
6. **Group the hits.** Neighboring windows fire on the same sign, so every connected group of hits is one box.
7. **Count.** The frame with the most boxes gives the size of the pickup. The trigger is then switched off for 10 frames.
8. **Sum** of the pickups is the prediction for the video.

![All steps for one pickup](examples/video14/pickup_3/0_overview.jpg)

### Training without labels

The outline of the sign is two polygons, a hook and a dot, typed into the script as 16 points. A positive sample is this outline drawn on a background patch with a dark border and a bright fill. Size, proportions, tilt (up to 10 degrees), position and opacity are random.

![Background patches and the same patches with a drawn sign](examples/training/2_samples.jpg)

Three patches are cut from every tenth frame, which gives 2115 background patches and 4230 samples in total. HOG describes a patch by the directions of its edges in 80 cells of 4x4 px, 2268 values per window. Edges do not depend on the color of a box, which is why the classifier works on grayscale.

The SVM keeps 107 of the samples as support vectors. It never sees a real sign labeled as one, and it still finds both the sign above the kart and the signs on the boxes. Its weights can be drawn like HOG cells:

![Weights of the linear SVM](examples/training/4_weights.jpg)

### The trigger

Boxes are in view most of the time and the kart drives past many of them, so a box that disappears is not a reliable signal. The "?" above the kart is. The window visits 81 positions in a 64x72 px area above the kart, and the best score stays below the threshold until the sign appears.

![Best score above the kart in every frame of a video](examples/video14/timeline.jpg)

![Score of every window position above the kart](examples/video14/pickup_3/3_trigger.jpg)

A sign with no box in the lane in the 4 frames before it is ignored. After a pickup the trigger is switched off for 10 frames, because the sign stays on screen for several frames.

### Counting the boxes

The lane is a strip in the middle of the region, 128 px wide (512 px in the frame). The sign on a box is flatter than the sign above the kart, so the lane is stretched vertically by 1 / 0.7 before the window slides over it. Without the stretch the MAE rises from 0.50 to 0.70.

Several neighboring windows fire on the same sign. `cv2.connectedComponents` joins them, and the number of groups is the number of boxes.

![The stretched lane, the windows that fired and their groups](examples/video14/pickup_3/5_lane.jpg)

Boxes shatter as the kart hits them, so the last frames before the sign show fewer boxes than the earlier ones. The pickup counts as the largest number seen in the 4 frames.

![Result of one pickup](examples/video14/pickup_3/6_result.jpg)

### Constants

| Constant | Value | Meaning |
|---|---|---|
| `REGION` | rows 0 to 552, columns 200 to 1080 | part of the frame that is used |
| `GLYPH` | rows 66 to 138, columns 77 to 141 of the small region | area above the kart where the sign pops up |
| `STRIP` | columns 46 to 174 of the small region | lane ahead of the kart |
| `WINDOW` | 32x40 px | sliding window, moved in steps of 4 px |
| `THRESHOLD` | 0.5 | minimum SVM score of a sign |
| `HISTORY` | 4 | frames before the sign that are searched for boxes |
| `COOLDOWN` | 10 | frames after a pickup in which a new one cannot start |

## Usage

Tested with Python 3.14, NumPy 2.5, OpenCV 5.0 and scikit-learn 1.9.

```
pip install -r requirements.txt
python item_box_counter.py data/
```

The script prints a single number, the MAE:

```
0.5
```

A run takes about 11 seconds on a laptop with 6 cores. Most of that time is video decoding, so the videos are loaded in parallel.

The dataset folder must contain the videos and a CSV file with the expected count for each of them:

```
data/
    count.csv
    videos/
        video1.mp4
        ...
```

```
video,count
video1,6
video2,3
```

To write the step-by-step images for every pickup into `examples/`:

```
python visualize.py
```

## Results

| Video | True count | Counted |
|---|---|---|
| video1 | 6 | 5 |
| video2 | 3 | 2 |
| video3 | 4 | 1 |
| video4 | 3 | 2 |
| video5 | 6 | 5 |
| video6 | 3 | 4 |
| video7 | 2 | 2 |
| video8 | 0 | 0 |
| video9 | 3 | 3 |
| video10 | 2 | 3 |
| video11 | 6 | 6 |
| video12 | 1 | 1 |
| video13 | 2 | 2 |
| video14 | 6 | 6 |
| video15 | 2 | 2 |
| video16 | 0 | 0 |
| video17 | 3 | 4 |
| video18 | 4 | 4 |
| video19 | 0 | 0 |
| video20 | 0 | 0 |

MAE: 0.50. Twelve of the 20 counts are exact, seven are off by one box and `video3` is off by three. The script finds 32 pickups, and none in the four videos where the player picks up nothing.

For comparison, always answering 3, the best constant, gives an MAE of 1.60. Counting every pickup as a single box gives 1.20, so the count in the lane is what brings the error down to 0.50.

The same 20 videos show how much the result depends on each choice:

| Change | MAE |
|---|---|
| Training set drawn with 20 other random seeds | 0.45 to 0.70, 0.55 on average |
| `COOLDOWN` from 5 to 25 frames | 0.50 to 0.55 |
| `THRESHOLD` from 0.1 to 1.0 | 0.50 to 0.80, lowest at 0.5 |
| `HISTORY` of 1, 2 or 3 frames | 1.25, 0.85, 0.60 |
| `HISTORY` from 5 to 10 frames | 0.55 to 0.60 |
| Lane not stretched | 0.70 |
| Lane as wide as the whole region | 1.40 |

## Example images

The `examples/` folder holds one subfolder per video and one for the training set.

| File | Content |
|---|---|
| `training/1_outline.png` | the two polygons of the sign |
| `training/2_samples.jpg` | background patches and the same patches with a drawn sign |
| `training/3_hog.jpg` | HOG cells of a background patch and of its positive sample |
| `training/4_weights.jpg` | weights of the SVM, drawn like HOG cells |
| `<video>/0_overview.jpg` | timeline and the result of every pickup on one sheet |
| `<video>/timeline.jpg` | best score above the kart and boxes in the lane, frame by frame |
| `<video>/pickup_<n>/` | one folder per pickup |

Every pickup folder has one image per step:

| File | Content |
|---|---|
| `0_overview.jpg` | all steps on one sheet |
| `1_frame.jpg` | the frame of the pickup and the areas the script looks at |
| `2_region.jpg` | the grayscale region the classifier sees |
| `3_trigger.jpg` | SVM score of every window position above the kart |
| `4_history.jpg` | the 4 frames before the sign with the boxes found in the lane |
| `5_lane.jpg` | the stretched lane, the windows that fired and their groups |
| `6_result.jpg` | the frame with the most boxes and the number that is counted |

In `timeline.jpg` the white curve is the best score above the kart and the red dashed line is the threshold. A green line is a pickup with the number of boxes it adds. A gray line is a sign that was ignored because no box was in the lane. The blue bars show how many boxes the classifier finds in the lane in each frame.

In `5_lane.jpg` every window that fired is drawn on the lane, and the grid next to it has one cell per window position. Windows of the same group share a color.

## Limitations

The dataset has one count per video, not one per pickup, so the cause of an error is read from the example images.

- The constants were tuned on these 20 videos and there is no separate test set.
- The areas are fixed. They assume a 1280x720 frame and the kart in the bottom middle of the screen.
- The lane is wider than the kart. A box beside the kart's path is counted even when the kart misses it. `video6`, `video10` and `video17` count one box too many.
- The signs in the training set are tilted by up to 10 degrees. When the camera rolls in a turn the boxes are tilted more and some are missed, as in `video3` and `video4`.
- One pickup in `video3` happens while the kart is in the air. The sign above the kart is drawn inside a glowing ring, its score stays below the threshold and the pickup is not seen.
- Background patches are cut at random and are not checked. Some of them contain a real sign and are still used as background.
- Two pickups less than 11 frames apart are counted as one.

## Videos

The videos are gameplay recordings of Mario Kart World. The game and its artwork belong to Nintendo. The videos are included for demonstration only.
