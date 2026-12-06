"""Read a completed S3231 form and write its predictions as JSON."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.mcq_detection import mark_regions, mark_scores
from src.pipeline import (
    MIN_MARK_SCORE, OPTIONS, REGISTRATION_MAX_SIDE, TEMPLATE_PATH,
    PredictionPipeline, predict, unreadable_prediction,
)
from src.registration import RegistrationError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        with Image.open(args.input) as image, Image.open(TEMPLATE_PATH) as template:
            result, _ = PredictionPipeline(template).run(image)
    except RegistrationError as exc:
        print(f"Alignment failed: {exc}", file=sys.stderr)
        result = unreadable_prediction()
    except (FileNotFoundError, UnidentifiedImageError) as exc:
        parser.exit(1, f"Image could not be opened: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
