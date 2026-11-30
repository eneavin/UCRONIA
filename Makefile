PY ?= python3

.PHONY: install test test-fast exp-mock

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

exp-mock:                   # small-scale campaign with the mock backend (CPU, about 5 minutes)
	$(PY) experiments/run.py --config configs/cpu_mock.yaml
