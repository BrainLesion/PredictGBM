# Predict-GBM

[![Python Versions](https://img.shields.io/pypi/pyversions/predict-gbm)](https://pypi.org/project/predict-gbm/)
[![Stable Version](https://img.shields.io/pypi/v/predict-gbm?label=stable)](https://pypi.python.org/pypi/predict-gbm/)
[![Documentation Status](https://readthedocs.org/projects/predictgbm/badge/?version=latest)](https://predictgbm.readthedocs.io/?badge=latest)
[![tests](https://github.com/BrainLesion/PredictGBM/actions/workflows/tests.yml/badge.svg)](https://github.com/BrainLesion/PredictGBM/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
<!-- [![codecov](https://codecov.io/gh/BrainLesion/predict-gbm/graph/badge.svg?token=A7FWUKO9Y4)](https://codecov.io/gh/BrainLesion/predict-gbm) -->

Providing a unified framework for evaluating and benchmarking glioblastoma models by assessing radiation plan coverage on recurrences observed in follow-up MRI exams.
## Features
- Easy-to-use image preprocessing and model evaluation pipeline that handles everything from DICOM conversion to registration, model prediction, radiation plan generation and evaluation.
- Dockered versions of recent glioblastoma growth models and instructions on including novel methods
- Access to a preprocessed glioblastoma dataset comprised of a few hundred subjects


## Installation

Prerequisites:
- **Docker**: Installation instructions on the official [website](https://docs.docker.com/get-docker/)
- **NVIDIA Container Toolkit**: Refer to the [NVIDIA install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and the official [GitHub page](https://github.com/NVIDIA/nvidia-container-toolkit)
- **dicom2niix**: Required if you plan to process raw DICOM data.

The package can be installed via pypi:

```bash
pip install predict-gbm
```

## Data and models

Preprocessed data can be obtained from [huggingface](https://huggingface.co/datasets/LZimmer/PREDICT-GBM).

Ready-to-use dockered versions are available for certain growth models from [huggingface](https://huggingface.co/LZimmer/PREDICT-GBM-Models). Placing them in `predict_gbm/data/models/` just like the `test_model.tar`, allows you to use them via `algo_id="test_model"`. Alternatively, an image stored anywhere else can be passed to `predict_tumor_growth` via `growth_model_path`, in which case `model_id` only determines the output filename. 

## Use cases and tutorials

Examples can be found in `/scripts`:

- [single_dicom.py](scripts/single_dicom.py) shows how to quickly process a single patient with DICOM files.
- [single_nifti.py](scripts/single_nifti.py) shows how to quickly process a single patient with NIfTI files.
- [dataset_example.py](scripts/dataset_example.py) shows how to use the PatientDataset to parse datasets.
- [stepwise_processing.py](scripts/stepwise_processing.py) shows how to run standalone pipeline components.
- [evaluate_predict_gbm.py](scripts/evaluate_predict_gbm.py) shows how to evaluate on the PredictGBM dataset.


## Adding new growth models

This repository can be used to perform inference or benchmark with your own tumor growth model. To this end, you need to create a docker image of your growth model. The following sections serve as guideline on how the image should be created. 

### Directory structure

Input and output data are passed to/from the container using mounted directories:

**Input:**

```bash
/mlcube_io0
   ┗ Patient-00000
      ┣ 00000-gm.nii.gz
      ┣ 00000-wm.nii.gz
      ┣ 00000-csf.nii.gz
      ┣ 00000-tumorseg.nii.gz
      ┗ 00000-pet.nii.gz
```

**Output:**

```bash
/mlcube_io1
   ┣ 00000.nii.gz
   ┗ 00000_params   (optional)
```

The optional directory `00000_params` can hold anything the model wants to keep besides the prediction, e.g. its fitted parameters. If present, it is saved as `growth_models/<model>/<model>_params` next to the prediction. Make it readable for all users, since containers usually run as root.

### Dockerfile example

Ensure the container adheres to the above I/O structure. An example Dockerfile could be:

```dockerfile
# Image and environment variables
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Install python
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev git && \
    apt-get clean && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --upgrade pip

WORKDIR /app

# Install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your code to workdir
COPY . .
ENTRYPOINT ["python3", "inference.py"]
```

## Citation

> If you use PREDICT-GBM in your research, please cite it to support the development!

Zimmer, L., Weidner, J., Balcerak, M., Kofler, F., Krupa, M., Ezhov, I., Cepeda, S., Zhang, R. Z., Lowengrub, J. S., Menze, B., & Wiestler, B. (2026). PREDICT-GBM: A multicenter platform advancing personalized glioblastoma radiotherapy planning. *npj Digital Medicine*, 9, 686. [https://doi.org/10.1038/s41746-026-03194-0](https://doi.org/10.1038/s41746-026-03194-0)

```
@article{zimmer2026predictgbm,
      title={PREDICT-GBM: A multicenter platform advancing personalized glioblastoma radiotherapy planning},
      author={Lucas Zimmer and Jonas Weidner and Michal Balcerak and Florian Kofler and Mara Krupa and Ivan Ezhov and Santiago Cepeda and Ray Zirui Zhang and John S. Lowengrub and Bjoern Menze and Benedikt Wiestler},
      journal={npj Digital Medicine},
      volume={9},
      number={1},
      pages={686},
      year={2026},
      publisher={Nature Publishing Group},
      doi={10.1038/s41746-026-03194-0},
      url={https://www.nature.com/articles/s41746-026-03194-0},
}
```

## Acknowledgements

This project builds on and uses components from the following repositories:

- [BrainLesion/preprocessing](https://github.com/BrainLesion/preprocessing)
- [BrainLesion/BraTS](https://github.com/BrainLesion/BraTS)
- [cwmok/DIRAC](https://github.com/cwmok/DIRAC)

### Reporting Bugs, Feature Requests and Questions

Please open a new issue [here](https://github.com/BrainLesion/PredictGBM/issues).

### Code contributions

Nice to have you on board! Please have a look at our [CONTRIBUTING.md](CONTRIBUTING.md) file.
