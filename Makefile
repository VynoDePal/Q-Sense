.PHONY: help install dev data train onnx docker run test clean

help: ## Show this help
	@echo "Q-Sense - Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	pip install -r requirements.txt

dev: ## Install dev dependencies
	pip install -r requirements-train.txt

data: ## Generate training dataset and sample Excel
	python3 training/generate_dataset.py
	python3 data/sample_excel/generate_sample.py

train: ## Train the column mapper model
	python3 training/train_column_mapper.py

onnx: ## Export model to ONNX format
	python3 training/export_onnx.py --verify

docker-build: ## Build Docker images
	cd docker && docker compose build

docker-run: ## Run API in Docker
	cd docker && docker compose up qsense-api

docker-train: ## Run training in Docker
	cd docker && docker compose --profile training run --rm qsense-train

run: ## Run API locally
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

init-db: ## Initialize database
	python3 -c "from src.database import init_database; init_database()"

test: ## Run tests (placeholder)
	@echo "Tests not yet implemented"

clean: ## Clean generated files
	rm -rf __pycache__ .pytest_cache
	rm -rf data/training/*
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
