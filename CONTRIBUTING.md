# Contributing to `gravmag-joint`

Contributions, bug reports, and scientific verification tests are welcome.

## Development Setup

```bash
git clone https://github.com/ahmaddidan/gravmag-joint.git
cd gravmag-joint
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

## Code Quality and Verification Checks

Before opening a pull request, verify that both static analysis and the full test suite pass cleanly:

```bash
ruff check src tests experiments
pytest -v
```

If you have the raw Umbul Niti Excel/KML archive locally, you may also run the optional raw-QC reproduction test:

```bash
UMBUL_NITI_RAW_DIR=/path/to/raw_umbul_niti pytest -v
```

## Guidelines

- Maintain exact analytical parity between CPU (`solvers_cpu.py`) and PyTorch (`solvers_torch.py`) implementations (`< 1e-9` relative model difference in `float64`).
- Add regression unit tests under `tests/` for every physics, numerical, or I/O change.
- Keep notebooks self-contained (GitHub-first, no external drive mounts) and write temporary outputs under `outputs/` (which is gitignored).
