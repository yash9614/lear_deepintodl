# Convenience commands for the repository root. Run `make help` to list them.
# Uses uv. Without make (for example on Windows), run the equivalent command
# shown in `make help`; see also the Quick Start in README.md.

.DEFAULT_GOAL := help
.PHONY: help setup run-concepts run-concepts-subset test links lock-check

SCRIPTS ?=

help: ## Show this help and the equivalent commands without make
	@echo 'make setup                     uv sync --locked'
	@echo 'make run-concepts              uv run --locked python concepts_code/run_all.py'
	@echo 'make run-concepts-subset SCRIPTS="03 08"'
	@echo '                               uv run --locked python concepts_code/run_all.py 03 08'
	@echo 'make links                     python tools/check_links.py && python tools/check_math.py'
	@echo 'make lock-check                uv lock --check'
	@echo 'make test                      run links, concept scripts and MLOps tests'
	@echo '                               uv run --locked --group dev python -m pytest MLOps_End_to_End -q'
	@echo ''
	@echo 'With pip: python concepts_code/run_all.py [03 08] in an activated virtual environment.'

setup: ## Create .venv and install the locked concept-script dependencies
	uv sync --locked

run-concepts: ## Run all concept scripts
	uv run --locked python concepts_code/run_all.py

run-concepts-subset: ## Run selected scripts, e.g. make run-concepts-subset SCRIPTS="03 08"
	@if [ -z "$(strip $(SCRIPTS))" ]; then echo 'Usage: make run-concepts-subset SCRIPTS="03 08"' >&2; exit 1; fi
	uv run --locked python concepts_code/run_all.py $(SCRIPTS)

links: ## Check relative links, anchors and math formatting
	uv run --locked python tools/check_links.py
	uv run --locked python tools/check_math.py

lock-check: ## Check that uv.lock matches pyproject.toml
	uv lock --check

test: links ## Run documentation checks, concept scripts and MLOps tests
	uv run --locked python concepts_code/run_all.py
	uv run --locked --group dev python -m pytest MLOps_End_to_End -q
