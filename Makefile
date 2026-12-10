SCRIPTS := $(wildcard chapters/*/[0-9][0-9]*.py)

.PHONY: setup setup-serve check-gpu smoke notebooks lint

# `make setup` remembers its extras in .uv-extras: a plain `uv run` would re-sync the default torch build
# and undo CUDA=cu126 (older GPUs) or setup-serve (vLLM pins its own torch).
BASE := --extra llm --extra deploy --extra dev
EXTRAS := $(or $(shell cat .uv-extras 2>/dev/null),$(BASE))

setup:            ## install everything except vLLM; GPUs older than RTX 20xx: make setup CUDA=cu126
	uv sync $(BASE) $(if $(CUDA),--extra $(CUDA))
	@echo "$(BASE) $(if $(CUDA),--extra $(CUDA))" > .uv-extras

setup-serve:      ## setup + vLLM for ch14 (Linux + NVIDIA, compute capability >= 7.0)
	uv sync $(BASE) --extra serve
	@echo "$(BASE) --extra serve" > .uv-extras

check-gpu:        ## print torch/CUDA/GPU info
	uv run $(EXTRAS) python chapters/00-setup/00_check_env.py

smoke:            ## run every chapter script in tiny SMOKE mode
	uv run $(EXTRAS) pytest -q

notebooks:        ## regenerate notebooks/ from the chapter scripts
	@for f in $(SCRIPTS); do \
		ch=$$(basename $$(dirname $$f)); mkdir -p notebooks/$$ch; \
		uv run $(EXTRAS) jupytext --quiet --to ipynb -o notebooks/$$ch/$$(basename $${f%.py}).ipynb $$f; \
	done; echo "notebooks/ updated"

lint:             ## works on any machine (no torch needed)
	uvx ruff check .
