.PHONY: install test serve eval eval-quick eval-full ablation plots report clean

PYTHON ?= .venv/bin/python
UV ?= uv

install:
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTHON) -m pytest tests/ -v

serve:
	$(PYTHON) -m uvicorn d3mas.server.app:app --host 0.0.0.0 --port 8000

eval:
	$(PYTHON) scripts/run_benchmark.py --config configs/default.yaml --benchmarks mmlu humaneval multihop commongen --benchmark-limits mmlu=300 humaneval=0 multihop=300 commongen=0

eval-quick:
	$(PYTHON) scripts/run_benchmark.py --config configs/default.yaml --benchmarks mmlu humaneval multihop commongen --limit 25

eval-full:
	$(PYTHON) scripts/run_benchmark.py --config configs/default.yaml --benchmarks mmlu humaneval multihop commongen --full-dataset

ablation:
	$(PYTHON) scripts/run_ablation_and_analysis.py --config configs/default.yaml --limit 25

plots:
	$(PYTHON) scripts/generate_plots.py

report:
	$(PYTHON) scripts/generate_comparison_report.py

clean:
	rm -rf __pycache__ .pytest_cache *.egg-info build dist
