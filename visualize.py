"""Write step-by-step images of the item_box_counter.py pipeline.

Usage:
    python visualize.py                          all videos in data/ -> examples/
    python visualize.py data --out examples      explicit dataset and output folders
    python visualize.py --only video14,video3    selected videos only

Written to <out>/training/:
    1_outline.png          the "?" outline that is drawn into the positive samples
    2_samples.jpg          background patches and the same patches with a drawn sign
    3_hog.jpg              HOG cells of a background patch and of its positive sample
    4_weights.jpg          weights of the SVM, drawn like HOG cells

Written to <out>/<video name>/:
    0_overview.jpg         timeline and the result of every pickup on one sheet
    timeline.jpg           best score above the kart and boxes in the lane, frame by frame
    pickup_<n>/            one folder per pickup:
        0_overview.jpg     all steps on one sheet
        1_frame.jpg        the frame of the pickup and the areas the script looks at
        2_region.jpg       the grayscale region the classifier sees
        3_trigger.jpg      SVM score of every window position above the kart
        4_history.jpg      the frames before the pickup with the boxes found in the lane
        5_lane.jpg         the stretched lane, the windows that fired and their groups
        6_result.jpg       the frame with the most boxes and the number that is counted

The steps repeat item_box_counter.count_picked with the same constants, and the counts are
checked against it.
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2

import item_box_counter as ib

STEP = 4            # stride of the sliding window and size of a HOG cell
SHRINK = 4          # the region is 4 times smaller than the frame
STRETCH = 1 / 0.7   # vertical stretch of the lane, as in ib.count_boxes

# BGR colors
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
LANE_COLOR = (255, 190, 60)
SIGN_COLOR = (0, 215, 255)
BOX_COLOR = (70, 255, 70)
HIT_COLOR = (70, 70, 255)
GROUP_COLORS = [(70, 255, 70), (255, 190, 60), (60, 200, 255), (255, 110, 255), (255, 255, 110), (130, 130, 255)]

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------------------------
# The pipeline, repeated with every intermediate result kept
# ---------------------------------------------------------------------------------------------

def window_scores(img, classifier):
    """SVM score of every window position, as a grid. ib.find_questions thresholds the same values."""
    features = ib.hog.compute(img, winStride=(STEP, STEP)).reshape(-1, ib.hog.getDescriptorSize())
    scores = features @ classifier.coef_[0] + classifier.intercept_[0]
    return scores.reshape(-1, (img.shape[1] - ib.WINDOW[0]) // STEP + 1)


def sign_area(region):
    """The part of the region above the kart."""
    y0, y1, x0, x1 = ib.GLYPH
    return region[y0:y1, x0:x1]


def lane_boxes(region, classifier):
    """Repeat ib.count_boxes. Boxes are the best window of every group, as (x, y, w, h) in region pixels."""
    lane = cv2.resize(region[:, ib.STRIP[0]:ib.STRIP[1]], None, fx=1, fy=STRETCH)
    scores = window_scores(lane, classifier)
    count, labels = cv2.connectedComponents((scores >= ib.THRESHOLD).astype(np.uint8))

    squeeze = region.shape[0] / lane.shape[0]       # from rows of the stretched lane back to region rows
    boxes = []
    for group in range(1, count):
        row, col = np.unravel_index(np.argmax(np.where(labels == group, scores, -np.inf)), scores.shape)
        boxes.append((ib.STRIP[0] + STEP * col, STEP * row * squeeze, ib.WINDOW[0], ib.WINDOW[1] * squeeze))
    return {'lane': lane, 'scores': scores, 'labels': labels, 'boxes': boxes}


def analyze_video(regions, classifier):
    """Repeat ib.count_picked on one video, keeping the score of every frame and every pickup."""
    best = np.array([window_scores(sign_area(region), classifier).max() for region in regions])
    in_lane = np.array([len(lane_boxes(region, classifier)['boxes']) for region in regions])

    pickups, ignored, last = [], [], -ib.COOLDOWN
    for i in range(ib.HISTORY, len(regions)):
        if i - last > ib.COOLDOWN and best[i] >= ib.THRESHOLD:
            history = list(range(i - ib.HISTORY, i))
            counts = [int(in_lane[j]) for j in history]
            if max(counts) > 0:
                pickups.append({'frame': i, 'history': history, 'counts': counts, 'boxes': max(counts),
                                'source': history[int(np.argmax(counts))]})
                last = i
            else:
                ignored.append(i)       # a sign with no box in the lane

    # The images must show exactly what the script counts
    counted = [ib.count_boxes(regions[p['source']], classifier) for p in pickups]
    assert counted == [p['boxes'] for p in pickups], 'visualization does not match count_boxes'
    assert sum(counted) == ib.count_picked(regions, classifier), 'visualization does not match count_picked'
    return {'best': best, 'in_lane': in_lane, 'pickups': pickups, 'ignored': ignored}


def training_samples(regions):
    """Repeat the sampling of ib.train_classifier. Returns the background patches and their positive samples."""
    np.random.seed(42)
    patches, positives = [], []
    for region in regions[::10]:
        for _ in range(3):
            top = np.random.randint(region.shape[0] - ib.WINDOW[1] + 1)
            left = np.random.randint(region.shape[1] - ib.WINDOW[0] + 1)
            patch = region[top:top + ib.WINDOW[1], left:left + ib.WINDOW[0]]
            patches.append(patch)
            positives.append(ib.draw_question(patch))
    return patches, positives


def hog_cells(descriptor):
    """Turn a window descriptor into one 9-bin histogram per cell, as an array of rows x columns x bins."""
    across, down = ib.WINDOW[0] // STEP, ib.WINDOW[1] // STEP

    # OpenCV stores blocks column by column, and the 2x2 cells of a block column by column too.
    # Every cell lies in up to four overlapping blocks, so its values are averaged.
    blocks = np.asarray(descriptor, np.float64).reshape(across - 1, down - 1, 2, 2, -1)
    cells = np.zeros((down, across, blocks.shape[-1]))
    seen = np.zeros((down, across, 1))
    for bx in range(across - 1):
        for by in range(down - 1):
            for cx in range(2):
                for cy in range(2):
                    cells[by + cy, bx + cx] += blocks[bx, by, cx, cy]
                    seen[by + cy, bx + cx] += 1
    return cells / seen


# ---------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------

def put(img, text, org, scale, color, thick):
    """Draw text with a black outline."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def with_header(img, lines, color=WHITE):
    """Put the title in a black strip above the image, so it never covers the picture."""
    header = np.zeros((10 + 26 * len(lines), img.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line, (10, 24 + 26 * i), FONT, 0.62, color, 2, cv2.LINE_AA)
    return np.vstack([header, img])


def gray_to_bgr(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def enlarge(img, factor):
    """Enlarge with visible pixels."""
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def fit_width(img, width):
    if img.shape[1] <= width:
        return img
    return cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)


def hstack(images, gap=16):
    """Put images side by side on a black background, aligned at the top."""
    height = max(img.shape[0] for img in images)
    parts = []
    for i, img in enumerate(images):
        if i:
            parts.append(np.zeros((height, gap, 3), np.uint8))
        parts.append(np.vstack([img, np.zeros((height - img.shape[0], img.shape[1], 3), np.uint8)]))
    return np.hstack(parts)


def vstack(images, gap=16):
    """Put images below each other on a black background, aligned at the left."""
    width = max(img.shape[1] for img in images)
    parts = []
    for i, img in enumerate(images):
        if i:
            parts.append(np.zeros((gap, width, 3), np.uint8))
        parts.append(np.hstack([img, np.zeros((img.shape[0], width - img.shape[1], 3), np.uint8)]))
    return np.vstack(parts)


def to_frame(box):
    """Turn (x, y, w, h) in region pixels into the two corners of the box in frame pixels."""
    x, y, w, h = box
    y0, y1, x0, x1 = ib.REGION
    return ((round(x0 + SHRINK * x), round(y0 + SHRINK * y)),
            (round(x0 + SHRINK * (x + w)), round(y0 + SHRINK * (y + h))))


def area_corners():
    """Corners of the lane and of the sign area in frame pixels."""
    gy0, gy1, gx0, gx1 = ib.GLYPH
    lane = to_frame((ib.STRIP[0], 0, ib.STRIP[1] - ib.STRIP[0], (ib.REGION[1] - ib.REGION[0]) / SHRINK))
    sign = to_frame((gx0, gy0, gx1 - gx0, gy1 - gy0))
    return lane, sign


def draw_areas(frame, dim=0.45, names=True):
    """Darken everything outside the region and outline the lane and the sign area."""
    y0, y1, x0, x1 = ib.REGION
    canvas = cv2.convertScaleAbs(frame, alpha=dim)
    canvas[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    lane, sign = area_corners()
    cv2.rectangle(canvas, lane[0], (lane[1][0] - 1, lane[1][1] - 1), LANE_COLOR, 2)
    cv2.rectangle(canvas, sign[0], (sign[1][0] - 1, sign[1][1] - 1), SIGN_COLOR, 2)
    if names:
        put(canvas, 'region', (x0 + 10, y0 + 30), 0.8, WHITE, 2)
        put(canvas, 'lane', (lane[0][0] + 10, y0 + 30), 0.8, LANE_COLOR, 2)
        put(canvas, 'sign area', (sign[0][0] + 10, sign[0][1] + 30), 0.8, SIGN_COLOR, 2)
    return canvas


def draw_lane(frame):
    """Mark the two edges of the lane."""
    canvas = frame.copy()
    lane, sign = area_corners()
    for x in (lane[0][0], lane[1][0] - 1):
        cv2.line(canvas, (x, lane[0][1]), (x, lane[1][1] - 1), LANE_COLOR, 2)
    return canvas


def draw_boxes(canvas, boxes, thick=3):
    """Outline the boxes found in the lane."""
    for box in boxes:
        p0, p1 = to_frame(box)
        cv2.rectangle(canvas, p0, p1, (0, 0, 0), thick + 3, cv2.LINE_AA)      # dark edge, so the outline shows on a bright box
        cv2.rectangle(canvas, p0, p1, BOX_COLOR, thick, cv2.LINE_AA)
    return canvas


def score_grid(scores, cell):
    """Draw a grid of window scores. Windows that fired are green."""
    rows, cols = scores.shape
    canvas = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for r in range(rows):
        for c in range(cols):
            score = scores[r, c]
            if score >= ib.THRESHOLD:
                color = (40, int(120 + 110 * min(score / 2.5, 1)), 40)
            else:
                level = int(30 + 90 * min(max((score + 3) / 3.5, 0), 1))
                color = (level, level, level)
            cv2.rectangle(canvas, (c * cell + 1, r * cell + 1), ((c + 1) * cell - 2, (r + 1) * cell - 2), color, -1)
            text = '%.1f' % score
            size = cv2.getTextSize(text, FONT, 0.4, 1)[0]
            cv2.putText(canvas, text, (c * cell + (cell - size[0]) // 2, r * cell + (cell + size[1]) // 2),
                        FONT, 0.4, WHITE, 1, cv2.LINE_AA)
    return canvas


def hog_picture(cells, size=48):
    """Draw cell histograms as strokes along the edge direction. A brighter stroke is a larger value."""
    rows, cols, bins = cells.shape
    peak = cells.max() or 1.0
    strokes = []
    for r in range(rows):
        for c in range(cols):
            for b in range(bins):
                strokes.append((cells[r, c, b] / peak, r, c, b))

    canvas = np.zeros((rows * size, cols * size), np.uint8)
    for value, r, c, b in sorted(strokes):                      # the brightest strokes are drawn last
        angle = np.pi * (b + 0.5) / bins                        # gradient direction of the bin
        dx, dy = -np.sin(angle) * size * 0.46, np.cos(angle) * size * 0.46      # an edge runs across its gradient
        cx, cy = c * size + size / 2, r * size + size / 2
        cv2.line(canvas, (round(cx - dx), round(cy - dy)), (round(cx + dx), round(cy + dy)),
                 int(255 * value ** 0.8), 2, cv2.LINE_AA)
    return gray_to_bgr(canvas)


def titled(img, title, color=WHITE):
    """Put a short title in a strip above a panel."""
    strip = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(strip, title, (4, 18), FONT, 0.5, color, 1, cv2.LINE_AA)
    return np.vstack([strip, img])


# ---------------------------------------------------------------------------------------------
# Training images
# ---------------------------------------------------------------------------------------------

def outline_image():
    """The two polygons of the sign on their 100x128 grid, with the dark border drawn around them."""
    scale, margin = 4, 20
    canvas = np.full(((128 + 2 * margin) * scale, (100 + 2 * margin) * scale, 3), 120, np.uint8)
    polygons = [((polygon + margin) * scale).astype(np.int32) for polygon in (ib.HOOK, ib.DOT)]

    # In a sample the outline is about 4 times smaller than the grid and the border is 6 px thick
    cv2.drawContours(canvas, polygons, -1, (45, 45, 45), 6 * 4 * scale, cv2.LINE_AA)
    cv2.drawContours(canvas, polygons, -1, (235, 235, 235), -1, cv2.LINE_AA)
    for polygon, color in zip(polygons, (HIT_COLOR, LANE_COLOR)):
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        for point in polygon:
            cv2.circle(canvas, (int(point[0]), int(point[1])), 5, color, -1, cv2.LINE_AA)
    return canvas


def samples_image(patches, positives, columns=14, pairs=3, factor=3):
    """Pairs of rows: background patches on top, the same patches with a drawn sign below."""
    chosen = np.linspace(0, len(patches) - 1, columns * pairs).astype(int)
    blocks = []
    for p in range(pairs):
        index = chosen[p * columns:(p + 1) * columns]
        top = hstack([gray_to_bgr(enlarge(patches[i], factor)) for i in index], gap=4)
        bottom = hstack([gray_to_bgr(enlarge(positives[i], factor)) for i in index], gap=4)
        blocks.append(vstack([top, bottom], gap=4))
    return vstack(blocks, gap=20)


def training_images(regions, classifier):
    """Return a list of (file name, image) for the training folder."""
    patches, positives = training_samples(regions)

    # The samples must be the ones the classifier was trained on
    features = np.array([ib.hog.compute(img) for pair in zip(patches, positives) for img in pair])
    assert np.allclose(features[classifier.support_], classifier.support_vectors_), 'samples do not match the classifier'

    images = [('1_outline.png', with_header(outline_image(), [
        '1. outline of the sign on a 100x128 grid',
        'hook (red) and dot (blue), bright fill, dark border']))]

    images.append(('2_samples.jpg', with_header(samples_image(patches, positives), [
        '2. training set: %d background patches (class 0) and the same patches with a drawn sign (class 1)'
        % len(patches),
        'upper row of each pair: background, lower row: sign of random size, tilt, position and opacity'])))

    pick = len(patches) // 2
    panels = [titled(gray_to_bgr(enlarge(patches[pick], 12)), 'background patch'),
              titled(hog_picture(hog_cells(ib.hog.compute(patches[pick]))), 'its HOG cells'),
              titled(gray_to_bgr(enlarge(positives[pick], 12)), 'the same patch with a sign'),
              titled(hog_picture(hog_cells(ib.hog.compute(positives[pick]))), 'its HOG cells')]
    cells = (ib.WINDOW[0] // STEP) * (ib.WINDOW[1] // STEP)
    images.append(('3_hog.jpg', with_header(hstack(panels), [
        '3. HOG: the %dx%d window has %d cells of %dx%d px, each with 9 edge directions'
        % (ib.WINDOW[0], ib.WINDOW[1], cells, STEP, STEP),
        'a stroke shows the direction of an edge, brighter means stronger; the descriptor has %d values'
        % ib.hog.getDescriptorSize()])))

    weights = classifier.coef_[0]
    panels = [titled(hog_picture(hog_cells(np.maximum(weights, 0))), 'edges that vote for a sign', BOX_COLOR),
              titled(hog_picture(hog_cells(np.maximum(-weights, 0))), 'edges that vote against a sign', HIT_COLOR)]
    images.append(('4_weights.jpg', with_header(hstack(panels), [
        '4. weights of the linear SVM, drawn like HOG cells',
        'trained on %d samples, %d of them are support vectors' % (len(features), len(classifier.support_))])))
    return images


# ---------------------------------------------------------------------------------------------
# Video images
# ---------------------------------------------------------------------------------------------

def timeline_image(name, true_text, analysis, width=1280):
    """Best score above the kart in every frame, the pickups, and the number of boxes found in the lane."""
    best, in_lane = analysis['best'], analysis['in_lane']
    frames = len(best)
    left, right, top, plot_h, gap, bars_h, bottom = 64, 24, 34, 230, 40, 72, 36
    low, high = -3.0, 3.0
    canvas = np.full((top + plot_h + gap + bars_h + bottom, width, 3), 18, np.uint8)
    bars_top = top + plot_h + gap

    def x_of(i):
        return left + i * (width - left - right) / max(frames - 1, 1)

    def y_of(score):
        return top + (high - min(max(score, low), high)) / (high - low) * plot_h

    # Axes
    for score in (-2, 0, 2):
        y = round(y_of(score))
        cv2.line(canvas, (left, y), (width - right, y), (60, 60, 60), 1)
        cv2.putText(canvas, '%d' % score, (left - 30, y + 5), FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    for count in (2, 4):
        y = round(bars_top + bars_h - count * bars_h / 4)
        cv2.line(canvas, (left, y), (width - right, y), (60, 60, 60), 1)
        cv2.putText(canvas, '%d' % count, (left - 30, y + 5), FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    tick = 100 if frames > 300 else 25
    for i in range(0, frames, tick):
        x = round(x_of(i))
        cv2.line(canvas, (x, bars_top + bars_h), (x, bars_top + bars_h + 5), GRAY, 1)
        cv2.putText(canvas, '%d' % i, (x - 12, bars_top + bars_h + 22), FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'score above the kart', (left + 6, top - 10), FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'boxes in the lane', (left + 6, bars_top - 10), FONT, 0.45, GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'frame', (8, bars_top + bars_h + 22), FONT, 0.45, GRAY, 1, cv2.LINE_AA)

    # Threshold as a dashed line
    y = round(y_of(ib.THRESHOLD))
    for x in range(left, width - right, 14):
        cv2.line(canvas, (x, y), (min(x + 7, width - right), y), HIT_COLOR, 1)
    cv2.putText(canvas, 'threshold %.1f' % ib.THRESHOLD, (left + 6, y - 6), FONT, 0.45, HIT_COLOR, 1, cv2.LINE_AA)

    # Boxes in the lane
    step = (width - left - right) / max(frames - 1, 1)
    for i, count in enumerate(in_lane):
        if count:
            x = x_of(i)
            height = min(count, 4) * bars_h / 4
            cv2.rectangle(canvas, (round(x - step / 2), round(bars_top + bars_h - height)),
                          (max(round(x + step / 2) - 1, round(x - step / 2)), bars_top + bars_h), LANE_COLOR, -1)
    cv2.line(canvas, (left, bars_top + bars_h), (width - right, bars_top + bars_h), GRAY, 1)

    # Score curve
    points = np.array([[x_of(i), y_of(score)] for i, score in enumerate(best)]).round().astype(np.int32)
    cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, WHITE, 1, cv2.LINE_AA)

    for i in analysis['ignored']:
        x = round(x_of(i))
        cv2.line(canvas, (x, top), (x, bars_top + bars_h), GRAY, 1)
    for pickup in analysis['pickups']:
        x = round(x_of(pickup['frame']))
        cv2.line(canvas, (x, top), (x, bars_top + bars_h), BOX_COLOR, 1, cv2.LINE_AA)
        cv2.circle(canvas, (x, round(y_of(best[pickup['frame']]))), 4, BOX_COLOR, -1, cv2.LINE_AA)
        put(canvas, '+%d' % pickup['boxes'], (min(x + 6, width - 40), top + 18), 0.6, BOX_COLOR, 2)

    counted = sum(p['boxes'] for p in analysis['pickups'])
    listed = ', '.join('+%d at frame %d' % (p['boxes'], p['frame']) for p in analysis['pickups']) or 'none'
    return with_header(canvas, [
        '%s: true %s, counted %d. Pickups (green): %s' % (name, true_text, counted, listed),
        'white: best score above the kart, blue: boxes found in the lane ahead of the kart'])


def pickup_steps(name, number, pickup, frames, regions, classifier):
    """Return a list of (file name, short title, image, header lines) for one pickup."""
    i = pickup['frame']
    source = pickup['source']
    steps = []

    # 1. The frame and the areas
    steps.append(('1_frame.jpg', '1. frame and areas', draw_areas(frames[i]), [
        '1. %s, frame %d: only the bright region is used' % (name, i),
        'lane: where boxes are counted, sign area: where a "?" pops up after a pickup']))

    # 2. What the classifier sees
    canvas = gray_to_bgr(enlarge(regions[i], SHRINK))
    gy0, gy1, gx0, gx1 = ib.GLYPH
    cv2.rectangle(canvas, (ib.STRIP[0] * SHRINK, 0), (ib.STRIP[1] * SHRINK - 1, canvas.shape[0] - 1), LANE_COLOR, 2)
    cv2.rectangle(canvas, (gx0 * SHRINK, gy0 * SHRINK), (gx1 * SHRINK - 1, gy1 * SHRINK - 1), SIGN_COLOR, 2)
    steps.append(('2_region.jpg', '2. region', canvas, [
        '2. region in grayscale, 4 times smaller: %dx%d px' % (regions[i].shape[1], regions[i].shape[0]),
        'shown enlarged; this is all the classifier sees']))

    # 3. The trigger: scores of the windows above the kart
    area = sign_area(regions[i])
    scores = window_scores(area, classifier)
    factor = 6
    canvas = gray_to_bgr(enlarge(area, factor))
    hits = sorted((scores[r, c], r, c) for r, c in zip(*np.where(scores >= ib.THRESHOLD)))
    for k, (score, r, c) in enumerate(hits):
        last = k == len(hits) - 1                   # the best window is drawn last and thicker
        p0 = (c * STEP * factor, r * STEP * factor)
        p1 = (p0[0] + ib.WINDOW[0] * factor - 1, p0[1] + ib.WINDOW[1] * factor - 1)
        cv2.rectangle(canvas, p0, p1, HIT_COLOR, 3 if last else 1, cv2.LINE_AA)
    grid = score_grid(scores, canvas.shape[0] // scores.shape[0])
    steps.append(('3_trigger.jpg', '3. trigger', hstack([canvas, grid]), [
        '3. trigger: the %dx%d window slides over the sign area, %d positions' % (
            ib.WINDOW[0], ib.WINDOW[1], scores.size),
        'left: windows that fired (red), right: score of each position; best %.2f, threshold %.1f' % (
            scores.max(), ib.THRESHOLD)]))

    # 4. The frames before the pickup
    found = dict((j, lane_boxes(regions[j], classifier)) for j in pickup['history'])
    tiles = []
    for j in pickup['history']:
        count = len(found[j]['boxes'])
        tile = draw_boxes(draw_lane(frames[j]), found[j]['boxes'], thick=4)
        text = 'frame %d: %d box%s' % (j, count, '' if count == 1 else 'es') + (' (used)' if j == source else '')
        put(tile, text, (16, 44), 1.2, BOX_COLOR if j == source else WHITE, 3)
        if j == source:
            cv2.rectangle(tile, (3, 3), (tile.shape[1] - 4, tile.shape[0] - 4), BOX_COLOR, 6)
        tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    canvas = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    steps.append(('4_history.jpg', '4. frames before', cv2.resize(canvas, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [
        '4. the %d frames before the sign: boxes found in the lane' % ib.HISTORY,
        'boxes shatter as the kart hits them, so the frame with the most boxes is used']))

    # 5. The stretched lane with the windows that fired, and the grid of hits
    tiles = []
    for j in pickup['history']:
        lane, labels = found[j]['lane'], found[j]['labels']
        picture = gray_to_bgr(enlarge(lane, 2))
        grid = np.full((labels.shape[0] * 9, labels.shape[1] * 9, 3), 28, np.uint8)
        for r, c in zip(*np.where(labels > 0)):
            color = GROUP_COLORS[(labels[r, c] - 1) % len(GROUP_COLORS)]
            p0 = (c * STEP * 2, r * STEP * 2)
            cv2.rectangle(picture, p0, (p0[0] + ib.WINDOW[0] * 2 - 1, p0[1] + ib.WINDOW[1] * 2 - 1), color, 1)
            cv2.rectangle(grid, (c * 9 + 1, r * 9 + 1), (c * 9 + 7, r * 9 + 7), color, -1)
        tile = hstack([picture, grid], gap=10)
        tiles.append(titled(tile, 'frame %d: %d group%s' % (j, labels.max(), '' if labels.max() == 1 else 's'),
                            BOX_COLOR if j == source else WHITE))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    canvas = vstack([hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    steps.append(('5_lane.jpg', '5. lane and groups', canvas, [
        '5. lane stretched vertically, windows with a score of %.1f or more' % ib.THRESHOLD,
        'right of each lane: one cell per window position; a connected group of hits is one box']))

    # 6. The result
    canvas = draw_boxes(draw_lane(frames[source]), found[source]['boxes'])
    lane, sign = area_corners()
    put(canvas, '+%d' % pickup['boxes'], (sign[1][0] + 16, sign[1][1] + 100), 3.2, BOX_COLOR, 8)
    steps.append(('6_result.jpg', '6. result', canvas, [
        '6. result: frame %d shows the most boxes, so pickup %d of %s counts as %d' % (
            source, number, name, pickup['boxes'])]))
    return steps


def overview(steps, columns=3, tile=(480, 270)):
    """All steps scaled down to tiles of the same size."""
    tiles = []
    for file_name, title, image, lines in steps:
        scale = min(tile[0] / image.shape[1], tile[1] / image.shape[0])
        small = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile[1], tile[0], 3), np.uint8)
        x, y = (tile[0] - small.shape[1]) // 2, (tile[1] - small.shape[0]) // 2
        canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
        tiles.append(titled(canvas, title))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[k:k + columns]) for k in range(0, len(tiles), columns)])


def read_frames(path, wanted):
    """Read the wanted frames of a video. Returns {frame number: BGR frame}."""
    frames = {}
    if not wanted:
        return frames
    cap = cv2.VideoCapture(path)
    for i in range(max(wanted) + 1):
        if not cap.grab():
            break
        if i in wanted:
            frames[i] = cap.retrieve()[1]
    cap.release()
    return frames


def save(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith('.png'):
        cv2.imwrite(path, image)
    else:
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 86])


def main():
    parser = argparse.ArgumentParser(description='Write step-by-step images of the item box counter pipeline')
    parser.add_argument('data', nargs='?', default='data', help='dataset folder with videos/ and count.csv')
    parser.add_argument('--out', default='examples', help='output folder')
    parser.add_argument('--only', default='', help='comma-separated video names to process')
    args = parser.parse_args()
    only = set(n for n in args.only.split(',') if n)

    with open(os.path.join(args.data, 'count.csv')) as f:
        rows = [row for row in list(csv.reader(f))[1:] if len(row) >= 2]

    # The classifier is trained on patches from all videos, so all of them are loaded
    paths = [os.path.join(args.data, 'videos', row[0].strip() + '.mp4') for row in rows]
    with ThreadPoolExecutor() as pool:
        videos = list(pool.map(ib.load_video, paths))
    everything = [region for video in videos for region in video]
    classifier = ib.train_classifier(everything)

    for file_name, image in training_images(everything, classifier):
        save(os.path.join(args.out, 'training', file_name), image)

    for row, path, regions in zip(rows, paths, videos):
        name, true_text = row[0].strip(), str(int(float(row[1])))
        if only and name not in only:
            continue
        analysis = analyze_video(regions, classifier)
        wanted = set(j for p in analysis['pickups'] for j in p['history'] + [p['frame']])
        frames = read_frames(path, wanted)

        timeline = timeline_image(name, true_text, analysis)
        save(os.path.join(args.out, name, 'timeline.jpg'), timeline)

        results = []
        for number, pickup in enumerate(analysis['pickups'], 1):
            steps = pickup_steps(name, number, pickup, frames, regions, classifier)
            folder = os.path.join(args.out, name, 'pickup_%d' % number)
            for file_name, title, image, lines in steps:
                save(os.path.join(folder, file_name), with_header(fit_width(image, 960), lines))
            save(os.path.join(folder, '0_overview.jpg'), overview(steps))
            results.append(('', 'pickup %d: frame %d, +%d' % (number, pickup['frame'], pickup['boxes']), steps[-1][2], []))

        sheet = [timeline]
        if results:
            sheet.append(fit_width(overview(results, columns=min(len(results), 4), tile=(640, 360)), timeline.shape[1]))
        save(os.path.join(args.out, name, '0_overview.jpg'), vstack(sheet, gap=8))

        counted = sum(p['boxes'] for p in analysis['pickups'])
        print('%-10s true %-3s counted %-3d pickups %d' % (name, true_text, counted, len(analysis['pickups'])))
    print('written to: %s' % args.out)


if __name__ == '__main__':
    main()
