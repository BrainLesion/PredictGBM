# Predict-GBM

Python package `predict_gbm` (Poetry): a framework for evaluating and benchmarking glioblastoma growth models by assessing how well a radiation plan covers the recurrences in follow-up MRI. It handles DICOM conversion, registration, model prediction (dockerized growth models), radiation plan generation and evaluation.

## Layout
- `predict_gbm/`: package with the subpackages `data`, `preprocessing`, `prediction`, `evaluation`, `utils`. `scripts/`: entry scripts. `tests/` mirrors the package (`evaluation`, `prediction`, `preprocessing`, `utils`). `docs/source/`: Sphinx documentation. `CONTRIBUTING.md`: how to add a model.

## Commands
```bash
poetry install --with dev
poetry run pytest
poetry run flake8 . --select=E9,F63,F7,F82
```
Python >= 3.10, Docker is needed for the growth models but not for the unit tests. flake8 max line length is 160 (`pyproject.toml`).

## Project-specific review points
- Patient data: never open, quote or commit images, DICOM files or tables from a real patient. Only the published preprocessed dataset of this project is fine.
- Registration direction (which image is moving and which is fixed), image space of the model input and of the radiation plan, and units (mm versus voxels, Gy) must stay consistent between `preprocessing`, `prediction` and `evaluation`.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude only reviews and answers in this repository, it does not push to branches.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: it is done automatically by black (a maintainer comments `/format` on the pull request).
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README, `docs/`) consistent, and that new behavior has a test.
