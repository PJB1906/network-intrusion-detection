# Network Intrusion Detection

An experimental Python project for evaluating network intrusion detectors across multiple data protocols and model families. The repository contains training and analysis code, saved per-run result metadata, tests, and a local progress dashboard.

## Repository layout

- `src/` — data processing, models, training, evaluation, and statistical analysis
- `experiments/` — saved search configurations and per-run result files
- `dashboard/` — local read-only progress monitor
- `tests/` — automated checks

Datasets, model weights, binary predictions, and local runtime logs are excluded. The code expects datasets to be supplied separately under `data/`.

## Setup

The project was developed on Windows with Python 3.14 and an NVIDIA GPU. Install dependencies in a virtual environment:

```powershell
python -m pip install -r requirements.txt
```

Run checks that do not need the excluded datasets:

```powershell
python -m pytest -q tests --ignore=tests/test_reproduce_unsw15.py
```

The full test suite also checks UNSW-NB15 data and requires its CSV files under `data/raw/unsw_nb15/`.

For the local dashboard, run `Open Progress Dashboard.cmd` on Windows. It reads local experiment files and serves the interface at `http://127.0.0.1:8765`.

The saved experiment files document results from this workspace; rerunning training requires the corresponding datasets and compute resources.
