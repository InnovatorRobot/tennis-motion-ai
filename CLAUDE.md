# Working in this repository

Tennis swing analysis. Python lives in `python/`, the C++ port is only planned. Read
`docs/architecture.md` before changing the structure, and `docs/extending.md` before adding a part.

## Commands (from `python/`)

- Setup: `uv sync --all-extras`
- Tests: `uv run pytest` (a few seconds, needs no data)
- Format and lint: `uv run ruff format . && uv run ruff check --fix .`
- Experiment: `uv run tmotion run -c ../configs/experiments/<name>.yaml`, then `uv run tmotion compare`

## Rules

- This repository is public. Never commit videos, skeletons, weights, runs or trained bundles.
- Add new behaviour as a registered component and a config. Don't edit the baseline to try an idea.
- Evaluate with players split between train and test. Report the interval, not only the accuracy.
- Stages import `schema.py` and `kinematics.py`, never each other's implementations.
- `SwingError` messages are shown to users, so write them in plain language.
- If `tests/test_golden.py` fails, you changed the contract with C++. Regenerate the file only if you
  meant to.
- THETIS video is mirrored: most right-handers look left-handed.
