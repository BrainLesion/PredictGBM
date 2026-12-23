# Predict-GBM

Python package `predict_gbm` (Poetry): a framework for evaluating and benchmarking glioblastoma growth models by assessing how well a radiation plan covers the recurrences in follow-up MRI. It handles DICOM conversion, registration, model prediction (dockerized growth models), radiation plan generation and evaluation.

## Layout
- `predict_gbm/`: package with the subpackages `data`, `preprocessing`, `prediction`, `evaluation`, `utils`. `scripts/`: example scripts (`dataset_example.py`, `evaluate_predict_gbm.py`, `single_dicom.py`, `single_nifti.py`, `stepwise_processing.py`) and a Docker test setup. `tests/` mirrors the package (`evaluation`, `prediction`, `preprocessing`, `utils`). `docs/source/`: Sphinx documentation. `CONTRIBUTING.md`: how to add a model.

## Commands
```bash
poetry install --with dev
poetry run pytest
poetry run flake8 . --select=E9,F63,F7,F82
```
Python >= 3.10. Docker and the NVIDIA Container Toolkit are needed to run the dockerized growth models (see README). CI runs flake8 for syntax errors (`--select=E9,F63,F7,F82`).

## Project-specific review points
- Patient data: never open, quote or commit images, DICOM files or tables from a real patient. The preprocessed dataset that the README links on Hugging Face (`LZimmer/PREDICT-GBM`) is fine.
- Registration direction (which image is moving and which is fixed), image space of the model input and of the radiation plan, and units (mm versus voxels, Gy) must stay consistent between `preprocessing`, `prediction` and `evaluation`.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: the lint workflow checks it with black, and a separate autoformat workflow fixes it. Never write a slash command (a word that starts with `/`) in a comment, because comments can trigger that workflow.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`, where the repository has one) consistent, and that new behavior has a test.
