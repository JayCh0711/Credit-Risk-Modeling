.PHONY: help install install-dev clean lint format test run-training

# Default target
help:
	@echo "Credit Risk Modeling - Available commands:"
	@echo ""
	@echo "  install       Install production dependencies"
	@echo "  install-dev   Install development dependencies"
	@echo "  clean         Clean build artifacts"
	@echo "  lint          Run linting checks"
	@echo "  format        Format code with black and isort"
	@echo "  test          Run tests with coverage"
	@echo "  run-training  Run model training pipeline"
	@echo "  run-eval      Run model evaluation"
	@echo "  docs          Generate documentation"

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements-dev.txt
	pip install -e .
	pre-commit install

# Cleaning
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name ".mypy_cache" -delete
	find . -type d -name "*.egg-info" -delete
	rm -rf build/ dist/ .coverage htmlcov/

# Code quality
lint:
	flake8 src/ tests/
	mypy src/
	pylint src/

format:
	black src/ tests/
	isort src/ tests/

# Testing
test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-fast:
	pytest tests/ -v -x --tb=short

# Model operations
run-training:
	python scripts/train_model.py --config configs/model_config.yaml

run-eval:
	python scripts/evaluate_model.py --config configs/model_config.yaml

run-validation:
	python scripts/run_validation.py --config configs/model_config.yaml

# Documentation
docs:
	cd docs && make html

# MLflow
mlflow-ui:
	mlflow ui --port 5000