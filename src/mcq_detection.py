"""Locate and score answer and student-number marks."""
import cv2
import numpy as np


def highpass(image):
    return image - cv2.GaussianBlur(image, (0, 0), 2)


def timing_digit_rows(observed):
    profile = np.percentile(observed[116:289, 836:876], 25, axis=1)
    low, high = np.percentile(profile, [15, 80])
    if high - low < 22:
        return None
    hits = np.flatnonzero(profile < (low + high) * 0.5) + 116
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    positions = np.array([run.mean() for run in runs if 3 <= len(run) <= 14])
    if len(positions) < 7:
        return None
    gaps = np.diff(positions)
    regular_gaps = gaps[(gaps >= 14) & (gaps <= 21)]
    if len(regular_gaps) < 5:
        return None
    spacing = np.median(regular_gaps)
    count = 9 if spacing >= 17.2 else 10
    indices = np.rint((positions - positions[0]) / spacing).astype(int)
    if indices[-1] != count - 1:
        return None
    pitch, top = np.polyfit(indices, positions, 1)
    if np.max(np.abs(positions - (top + pitch * indices))) > 3:
        return None
    return top + pitch * np.arange(count)


def refine_regions(reference, observed, regions):
    """Find local offsets from printed rows in each five-question block."""
    target = highpass(reference)
    scan = highpass(observed)
    refined = regions.copy()
    for start in range(0, len(regions), 5):
        group = regions[start:start+5]
        x0 = round(group[0, 0, 0]) - 24
        x1 = round(group[0, -1, 0]) + 9
        y0 = round(group[0, 0, 1]) - 7
        y1 = round(group[-1, 0, 1]) + 8
        search = scan[y0-12:y1+12, x0-10:x1+10]
        match = cv2.matchTemplate(search, target[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
        _, quality, _, (x, y) = cv2.minMaxLoc(match)
        if quality >= 0.25:
            refined[start:start+5] += [x-10, y-12]
    return refined


def relative_band_scores(observed, regions):
    centers = np.rint(regions).astype(int)
    y, x = np.ogrid[-6:7, -8:9]
    data = observed[centers[..., 1, None, None] + y,
                    centers[..., 0, None, None] + x]
    baseline = np.percentile(data, 78, axis=(-2, -1), keepdims=True)
    ink = np.maximum(baseline - data, 0)
    inner = ink[..., 3:10, 2:-2]
    band = np.maximum.reduce([
        inner[..., 1:4, :].mean(axis=(-2, -1)),
        inner[..., 2:5, :].mean(axis=(-2, -1)),
        inner[..., 3:6, :].mean(axis=(-2, -1)),
    ])
    return band - np.median(band, axis=-1, keepdims=True)


def select_option(scores, options, threshold, ambiguity_ratio=0.0):
    """Accept one clear mark and reject competing marks of similar strength."""
    strongest, runner_up = np.argsort(scores)[-2:][::-1]
    top, second = scores[strongest], scores[runner_up]
    if top < threshold or (second >= threshold and second >= top * ambiguity_ratio):
        return None
    return options[strongest]


def mark_regions():
    blocks = [
        (96, 92, (377, 524, 670, 817, 964, 1111), 21.45),
        (310, 305, (379, 525, 670, 816, 963, 1111), 21.35),
        (522, 520, (380, 525, 670, 815, 963, 1110), 21.25),
        (734, 732, (379, 525, 670, 816, 963, 1110), 21.35),
    ]
    answers = []
    for start_x, end_x, groups, pitch in blocks:
        for group, start_y in enumerate(groups):
            for row in range(5):
                x = start_x + (end_x - start_x) * (5 * group + row) / 29
                y = start_y + row * (21.65 + 0.11 * group)
                answers.append([(x + col * pitch, y) for col in range(5)])
    student_number = [
        [(671.5 + col * 21.15, 129 + digit * 16.1) for digit in range(10)]
        for col in range(8)
    ]
    return student_number, answers


def mark_scores(darkening, centers):
    scores = []
    for x, y in centers:
        x, y = round(x), round(y)
        # The center band favors the horizontal stroke specified on the form.
        patch = darkening[y - 1:y + 2, x - 6:x + 7]
        surroundings = darkening[y - 5:y + 6, x - 8:x + 9]
        background = np.median(np.concatenate((surroundings[:3].ravel(),
                                                surroundings[-3:].ravel())))
        scores.append(float(np.maximum(patch - background, 0).mean()))
    return scores


def selected_mark(darkening, centers, options, min_mark_score):
    marked = [
        option for option, score in zip(options, mark_scores(darkening, centers))
        if score >= min_mark_score
    ]
    return marked[0] if len(marked) == 1 else None
