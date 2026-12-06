"""Run template registration and read a complete form."""
from pathlib import Path

import numpy as np

from .mcq_detection import (
    mark_regions, mark_scores, refine_regions, relative_band_scores, select_option,
    timing_digit_rows,
)
from .preprocessing import grayscale_float
from .registration import TemplateRegistration
from .text_recognition import recognize_handwriting

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "assets" / "s3231-template.png"
OPTIONS = "ABCDE"
MIN_MARK_SCORE = 20.0
REGISTRATION_MAX_SIDE = 1600
RELATIVE_ANSWER_THRESHOLD = 24.0
RELATIVE_ID_THRESHOLD = 20.0


def excess_competitors(scores, threshold):
    """Detect widespread disagreement with the blank reference."""
    competing = np.count_nonzero(np.count_nonzero(scores >= threshold, axis=1) > 1)
    return competing >= len(scores) / 4


def relative_answers_at_regions(reference, observed, questions, *, check_nominal=False):
    nominal = np.asarray(questions)
    refined = refine_regions(reference, observed, nominal)
    refined_scores = relative_band_scores(observed, refined)
    answers = [
        select_option(scores, OPTIONS, RELATIVE_ANSWER_THRESHOLD, 0.60)
        for scores in refined_scores
    ]
    if not check_nominal:
        return answers

    # A small local shift can weaken a thin stroke. Recover it only when
    # both placements favor the same option and the nominal score is clear.
    unresolved = [i for i, answer in enumerate(answers) if answer is None
                  and 0 < refined_scores[i].max() < RELATIVE_ANSWER_THRESHOLD]
    if unresolved:
        nominal_scores = relative_band_scores(observed, nominal[unresolved])
        for i, scores in zip(unresolved, nominal_scores):
            candidate = select_option(scores, OPTIONS, RELATIVE_ANSWER_THRESHOLD, 0.60)
            if candidate == OPTIONS[int(refined_scores[i].argmax())]:
                answers[i] = candidate
    return answers


def unreadable_prediction():
    return {
        "student_number": None,
        "answers": {str(i): None for i in range(1, 121)},
        **recognize_handwriting(None),
    }


def predict(image, template, min_mark_score=MIN_MARK_SCORE, *, baseline=False):
    if image.size != template.size:
        raise ValueError(
            f"Expected an aligned {template.width}x{template.height} image, "
            f"received {image.width}x{image.height}."
        )
    reference = grayscale_float(template)
    observed = grayscale_float(image)
    digits, questions = mark_regions()
    timing_rows = None if baseline else timing_digit_rows(observed)
    nine_rows = timing_rows is not None and len(timing_rows) == 9
    darkening = reference - observed
    if not nine_rows:
        digit_scores = np.asarray([mark_scores(darkening, column) for column in digits])
        answer_scores = np.asarray([mark_scores(darkening, row) for row in questions])
    relative_digits = nine_rows or (
        not baseline and excess_competitors(digit_scores, min_mark_score)
    )
    relative_answers = nine_rows or (
        not baseline and excess_competitors(answer_scores, min_mark_score)
    )

    if relative_digits:
        rows = timing_rows if timing_rows is not None else [y for _, y in digits[0]]
        digit_regions = np.array([
            [(column[0][0], row_y) for row_y in rows] for column in digits
        ])
        student_number = [
            select_option(scores, "0123456789", RELATIVE_ID_THRESHOLD, 0.55)
            for scores in relative_band_scores(observed, digit_regions)
        ]
    else:
        student_number = [
            select_option(scores, "0123456789", min_mark_score) for scores in digit_scores
        ]

    if relative_answers:
        answers = relative_answers_at_regions(reference, observed, questions,
                                              check_nominal=not nine_rows)
    else:
        answers = [select_option(scores, OPTIONS, min_mark_score) for scores in answer_scores]
    return {
        "student_number": None if None in student_number else "".join(student_number),
        "answers": {str(index): answer for index, answer in enumerate(answers, 1)},
        **recognize_handwriting(image),
    }


class PredictionPipeline:
    def __init__(self, template, min_mark_score=MIN_MARK_SCORE, *, baseline=False,
                 assume_aligned=False):
        self.template = template
        self.min_mark_score = min_mark_score
        self.baseline = baseline
        self.registration = None if assume_aligned else TemplateRegistration(
            template, None if baseline else REGISTRATION_MAX_SIDE
        )

    def run(self, image):
        aligned = self.registration.align(image) if self.registration else image
        result = predict(aligned, self.template, self.min_mark_score, baseline=self.baseline)
        return result, aligned
