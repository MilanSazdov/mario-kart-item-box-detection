"""Count the item boxes a player picks up in Mario Kart World gameplay videos.

Usage:    python item_box_counter.py <dataset_folder>
Expects:  <dataset_folder>/videos/<name>.mp4 and <dataset_folder>/count.csv
Prints:   the mean absolute error (MAE) against the counts in count.csv
"""

import sys
import os
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
from sklearn.svm import SVC

# Outline of the "?" sign as two polygons on a 100x128 grid
HOOK = np.array([(0, 40), (22, 0), (85, 10), (100, 58), (70, 68), (70, 83),
                 (37, 86), (35, 56), (68, 46), (65, 33), (35, 31), (29, 51)])
DOT = np.array([(37, 98), (70, 96), (71, 126), (38, 128)])

# REGION is in pixels of a 1280x720 frame. GLYPH and STRIP are in pixels of the region after it is shrunk 4 times.
REGION = (0, 552, 200, 1080)    # y0, y1, x0, x1 of the track ahead of the kart
GLYPH = (66, 138, 77, 141)      # y0, y1, x0, x1 of the spot above the kart where a "?" pops up after a pickup
STRIP = (46, 174)               # x0, x1 of the lane the kart drives through

WINDOW = (32, 40)       # width and height of the sliding window
THRESHOLD = 0.5         # minimum SVM score for a window to count as a "?"
HISTORY = 4             # number of frames before a pickup that are searched for boxes
COOLDOWN = 10           # number of frames after a pickup in which a new one cannot start

# HOG with 4x4 px cells, blocks of 2x2 cells and 9 orientation bins
hog = cv2.HOGDescriptor(_winSize=WINDOW, _blockSize=(8, 8), _blockStride=(4, 4), _cellSize=(4, 4), _nbins=9)


def load_video(video_path):
    """Return the grayscale, 4 times smaller REGION of every frame."""
    y0, y1, x0, x1 = REGION
    regions = []

    cap = cv2.VideoCapture(video_path)
    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break

        region = cv2.resize(frame[y0:y1, x0:x1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        regions.append(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY))

    cap.release()
    return regions


def draw_question(patch):
    """Positive sample: a "?" of random size, tilt, position and opacity drawn on a background patch."""
    width = np.random.uniform(21, 27) / 100
    size = [width, width * np.random.uniform(0.9, 1.1)]
    angle = np.radians(np.random.uniform(-10, 10))
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    center = np.array(WINDOW) / 2 + np.random.uniform(-2, 2, 2)

    # Move the outline so its middle (50, 64) is at the origin, scale and rotate it, then place it in the window
    polygons = [np.round((polygon - [50, 64]) * size @ rotation + center).astype(np.int32) for polygon in (HOOK, DOT)]

    sample = patch.copy()
    cv2.drawContours(sample, polygons, -1, np.random.randint(0, 110), 6, cv2.LINE_AA)       # dark border
    cv2.drawContours(sample, polygons, -1, np.random.randint(150, 255), -1, cv2.LINE_AA)    # bright fill

    alpha = np.random.uniform(0.6, 1.0)     # the sign in the game is partly transparent
    return (alpha * sample + (1 - alpha) * patch).astype(np.uint8)


def train_classifier(regions):
    """Train an SVM that decides whether a window shows a "?"."""
    np.random.seed(42)      # the same training set on every run
    x, y = [], []

    # Three random patches from every tenth frame. Each patch is used twice:
    # unchanged as background (class 0) and with a drawn "?" (class 1).
    for region in regions[::10]:
        for _ in range(3):
            top = np.random.randint(region.shape[0] - WINDOW[1] + 1)
            left = np.random.randint(region.shape[1] - WINDOW[0] + 1)
            patch = region[top:top + WINDOW[1], left:left + WINDOW[0]]

            x += [hog.compute(patch), hog.compute(draw_question(patch))]
            y += [0, 1]

    return SVC(kernel='linear').fit(np.array(x), np.array(y))


def find_questions(img, classifier):
    """Slide the window over the image in steps of 4 px. Return a grid with 1 where the SVM found a "?"."""
    # A single call computes the descriptors of all window positions, row by row
    features = hog.compute(img, winStride=(4, 4)).reshape(-1, hog.getDescriptorSize())

    # The score of a linear SVM is w * x + b, the same value that decision_function returns
    scores = features @ classifier.coef_[0] + classifier.intercept_[0]

    columns = (img.shape[1] - WINDOW[0]) // 4 + 1
    return (scores >= THRESHOLD).reshape(-1, columns).astype(np.uint8)


def count_boxes(region, classifier):
    """Count the boxes in the lane ahead of the kart."""
    # The "?" on a box is flatter than the one above the kart.
    # Stretching the lane vertically gives it the shape the SVM was trained on.
    strip = cv2.resize(region[:, STRIP[0]:STRIP[1]], None, fx=1, fy=1 / 0.7)

    # Neighboring windows fire on the same sign, so every connected group of hits is one box
    groups, _ = cv2.connectedComponents(find_questions(strip, classifier))
    return groups - 1       # label 0 is the background


def count_picked(regions, classifier):
    """Count the boxes the player picked up in one video."""
    y0, y1, x0, x1 = GLYPH
    picked, last = 0, -COOLDOWN

    for i in range(HISTORY, len(regions)):
        # A "?" above the kart means the player has just picked up a box
        if i - last > COOLDOWN and find_questions(regions[i][y0:y1, x0:x1], classifier).any():
            # Boxes shatter as the kart hits them, so take the earlier frame that shows the most
            boxes = max(count_boxes(region, classifier) for region in regions[i - HISTORY:i])

            if boxes > 0:       # a sign with no box ahead of the kart is not a pickup
                picked += boxes
                last = i

    return picked


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
    with open(os.path.join(folder, 'count.csv')) as f:
        rows = [row for row in list(csv.reader(f))[1:] if len(row) >= 2]

    # Decoding takes most of the run time, so the videos are loaded in parallel
    paths = [os.path.join(folder, 'videos', row[0].strip() + '.mp4') for row in rows]
    with ThreadPoolExecutor() as pool:
        regions = list(pool.map(load_video, paths))
    classifier = train_classifier([region for video in regions for region in video])

    errors = [abs(count_picked(video, classifier) - float(row[1])) for video, row in zip(regions, rows)]
    print(sum(errors) / len(errors))


if __name__ == '__main__':
    main()
