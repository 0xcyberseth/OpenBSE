# behavior-engine

Behavioral analysis engine for open-weight PyTorch / Hugging Face models: detect anomalous outputs, compare model versions, analyse activations, test input-dependent behaviour, detect distribution shift, investigate backdoors.

Status: milestone M1 (harness) in progress. The CLI is coming in M1.

## Install

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or any torch build
pip install -e ".[dev,stats]"
```

Optional extras: `mlflow` (experiment tracking with MLflow) and `stats`
(scipy, scikit-learn, statsmodels). Install with, for example,
`pip install -e ".[dev,stats,mlflow]"`.

## Run the tests

The test suite runs offline on CPU and builds tiny models locally, so no Hugging Face
downloads are needed. Set `HF_HUB_OFFLINE=1` to make sure nothing reaches the network.

```bash
export HF_HUB_OFFLINE=1
pytest -q                      # full suite
pytest -q -m "not slow"        # skip long-running tests
ruff check src tests
ruff format --check src tests
```

Install the git hooks once with `pre-commit install` to run ruff and basic file checks
before each commit.

## Documentation

Design notes, milestones and team rules live in [`docs/`](docs/). Start with
[`docs/TEAM.md`](docs/TEAM.md).
