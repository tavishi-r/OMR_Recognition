"""Evaluate S3231 OMR against either generated dataset archive."""
import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from src.pipeline import MIN_MARK_SCORE, OPTIONS, TEMPLATE_PATH, PredictionPipeline
from src.registration import RegistrationError


def dataset_records(archive, split):
    if "labels.csv" in archive.namelist():
        csv_text = archive.read("labels.csv").decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(csv_text)):
            if row["split"] == ("val" if split == "validation" else split):
                student_number = row["student_number"]
                expected_id = student_number if re.fullmatch(r"[0-9]{8}", student_number) else None
                yield (f"images/{row['split']}/{row['form_id']}.jpg", expected_id,
                       [row[f"q{i}"] for i in range(1, 121)], int(row["n_answered"]))
        return

    target_split = "validation" if split == "val" else split
    for line in archive.read("manifest.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] == target_split:
            label = json.loads(archive.read(row["label"]))
            raw_answers = ["".join(row["answer_marks"][str(i)]) or "-" for i in range(1, 121)]
            yield row["image"], label["student_number"], raw_answers, row["active_questions"]


def evaluate(dataset, split, min_mark_score, assume_aligned=False, *, baseline=False):
    totals = Counter()
    correct = Counter()
    with ZipFile(dataset) as archive, Image.open(TEMPLATE_PATH) as template:
        pipeline = PredictionPipeline(template, min_mark_score, baseline=baseline,
                                      assume_aligned=assume_aligned)
        for path, expected_id, raw_answers, active_questions in dataset_records(archive, split):
            with Image.open(io.BytesIO(archive.read(path))) as image:
                try:
                    result, _ = pipeline.run(image)
                except RegistrationError:
                    result = None
            totals["alignment_success"] += 1
            correct["alignment_success"] += result is not None
            id_correct = result is not None and result["student_number"] == expected_id
            form_correct = id_correct
            totals.update(["student_number", "exact_form"])
            correct["student_number"] += id_correct
            for i, raw in enumerate(raw_answers, 1):
                expected = raw if len(raw) == 1 and raw in OPTIONS else None
                matched = result is not None and result["answers"][str(i)] == expected
                form_correct &= matched
                groups = ["per_question"]
                if i <= active_questions:
                    groups.append("active_question")
                groups.append("blank" if raw == "-" else "invalid" if expected is None else "single")
                totals.update(groups)
                for group in groups:
                    correct[group] += matched
            correct["exact_form"] += form_correct
    if not totals:
        raise ValueError(f"No forms found for split {split!r}.")
    if assume_aligned:
        totals.pop("alignment_success")
    return {
        metric: {"correct": correct[metric], "total": count,
                 "accuracy": correct[metric] / count}
        for metric, count in totals.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "validation", "test"], default="train")
    parser.add_argument("--threshold", type=float, default=MIN_MARK_SCORE)
    parser.add_argument("--assume-aligned", action="store_true",
                        help="Skip registration for images rendered in template coordinates.")
    parser.add_argument("--baseline", action="store_true",
                        help="Use the original full-resolution registration and fixed grid.")
    args = parser.parse_args()
    report = evaluate(args.dataset, args.split, args.threshold, args.assume_aligned,
                      baseline=args.baseline)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
