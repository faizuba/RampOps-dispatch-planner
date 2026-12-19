# Shortcuts for the commands in the README. Run `make` to list them.
# They use whichever Python is active, so activate .venv first.
# Override either with e.g. `make test PYTHON=python3.13`.
PYTHON ?= python
RUFF ?= ruff

.DEFAULT_GOAL := help
.PHONY: help install lint test check run

help:  ## List the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  make %-8s %s\n", $$1, $$2}'

install:  ## Install the app, test and lint packages
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:  ## Check style with ruff (same as CI)
	$(RUFF) check .

test:  ## Run the pytest suite
	$(PYTHON) -m pytest -q

check: lint test  ## Lint, then test: what CI runs on every push

run:  ## Start the Streamlit app on http://localhost:8501
	$(PYTHON) -m streamlit run app.py
