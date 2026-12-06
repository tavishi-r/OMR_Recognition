# S3231 Optical Mark Recognition

The predictor aligns an input sheet to the replacement S3231 scan using SIFT feature matches and a RANSAC homography. It detects features on a copy capped at 1,600 pixels on its longest side and warps the full image. The printed timing marks distinguish the nine-row student-number grid found in the original p39 captures from the ten-row replacement template.

- Nine-row sheets use timing marks to locate the student-number rows, local registration for each five-question block, and relative darkness to score marks. Competing marks of similar strength produce null.
- Ten-row sheets use template subtraction with local background correction. Exactly one mark must clear the threshold.

If template subtraction finds multiple candidates in at least a quarter of
the answer rows or digit columns, the predictor switches the affected group
to relative darkness. This limits false marks caused by differences between
the printed page and the reference scan. The fallback uses the same score
and ambiguity thresholds as the nine-row detector.
On ten-row sheets using this fallback, a weak mark after local refinement
can be recovered at its nominal position if both positions favor the same
option and the nominal score passes the existing acceptance checks.

The optional handwriting fields are returned as null.

## Run

The code was tested with Python 3.14. Install the pinned dependencies with
`python -m pip install -r requirements.txt`. Extract a JPEG from
`data/development.zip` or use your own S3231 scan, then run:

```powershell
python predict.py --input path/to/form.jpg --output prediction.json
```

The predictor writes all six required JSON fields and all 120 question keys.
When a readable image cannot be aligned, it writes null for all fields and
questions and reports the alignment failure on standard error. An unreadable
or missing input file exits with an error.

Evaluate registration and recognition together on the bundled validation sheets:

```powershell
python evaluate.py --dataset data/development.zip --split validation
```

Open `evaluate.ipynb` with a Python kernel from the same environment and run
all cells. It reads the bundled data and uses the same pipeline as the CLI.
For a command-line notebook check, run `jupyter execute evaluate.ipynb`.

The evaluator reports student-number, per-question and exact-form
accuracy. Failed alignments count as errors for the entire form.
Use `--baseline` to evaluate the original full-resolution alignment
and fixed grid.

## Reference and weights

The supplied blank reference is included under `assets/`. All prediction
paths resolve from the project directory. The pipeline uses CPU image
processing and has no trained weights to download.
