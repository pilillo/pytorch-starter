SCRIPTS := $(wildcard chapters/*/[0-9][0-9]*.py)

.PHONY: setup check-gpu smoke notebooks lint

setup:            ## install everything (run on the Ryzen / any Linux+CUDA box)
	uv sync --all-extras

check-gpu:        ## print torch/CUDA/GPU info
	uv run python chapters/00-setup/00_check_env.py

smoke:            ## run every chapter script in tiny SMOKE mode
	uv run pytest -q

notebooks:        ## regenerate notebooks/ from the chapter scripts
	@for f in $(SCRIPTS); do \
		ch=$$(basename $$(dirname $$f)); mkdir -p notebooks/$$ch; \
		uv run jupytext --quiet --to ipynb -o notebooks/$$ch/$$(basename $${f%.py}).ipynb $$f; \
	done; echo "notebooks/ updated"

lint:             ## works on any machine (no torch needed)
	uvx ruff check .
