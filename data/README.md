# Development data

`development.zip` contains the 32 synthetic validation JPEGs, their matching JSON labels, and a manifest with the raw marks. The student numbers are generated. The manifest distinguishes blanks from invalid responses even though both map to JSON null. The packaged notebook uses this archive directly.

The forms were generated from the supplied replacement S3231 scan. The included generator uses seed 3231 and varies marking style, rotation, perspective, lighting, blur, noise, and resolution. The full generated set was split into 96 training, 32 validation, and 32 test images. Only validation images are included here. To regenerate the full set, extract `generate_dataset.py` and `README.txt` from this archive and follow the generation instructions in `README.txt`. The source PDF and pypdfium2 are required only for regeneration.

The course's held-back forms are separate. The optional original-capture experiment used a locally available, separately labelled contributor archive. Those original files are not required to run the predictor or the bundled notebook.
