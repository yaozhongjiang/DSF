.PHONY: install install-core test smoke prompts check aggregate figures reproduce-smoke pack

install:
	python -m pip install --no-build-isolation -e '.[hf,hosted,dev]'

install-core:
	python -m pip install --no-build-isolation -e .

test:
	pytest -q

check:
	python scripts/check_env.py --stage smoke

smoke:
	python scripts/check_env.py --stage smoke
	python -m lorasteer.cli suite --suite configs/suites/smoke_toy.yaml --output-root outputs_smoke --keep-going

reproduce-smoke:
	bash scripts/reproduce.sh smoke

prompts:
	python -m lorasteer.cli prepare-prompts --root data/prompt_sets

aggregate:
	python -m lorasteer.cli aggregate --output-root outputs_hf

figures:
	python scripts/render_paper_artifacts.py --output-root outputs_hf --figure-dir paper/generated

pack:
	bash scripts/pack_release.sh
