.PHONY: help install setup test clean run-lda run-kmeans run-bert run-all lint format

# Default target
help:
	@echo "Hybrid Topic Modeling System - Available Commands"
	@echo "=================================================="
	@echo "Setup & Installation:"
	@echo "  make install       - Install Python dependencies"
	@echo "  make setup         - Complete setup (venv + deps + NLTK data)"
	@echo ""
	@echo "Data Preparation:"
	@echo "  make generate-data - Generate synthetic sample data"
	@echo ""
	@echo "Model Training:"
	@echo "  make run-lda       - Train LDA model"
	@echo "  make run-kmeans    - Train K-means model"
	@echo "  make run-bert      - Train BERTopic model"
	@echo "  make run-all       - Train all models"
	@echo "  make run-pipeline  - Run complete workflow with all models"
	@echo ""
	@echo "Testing & Quality:"
	@echo "  make test          - Run pytest tests"
	@echo "  make lint          - Run code linting (flake8)"
	@echo "  make format        - Format code (black)"
	@echo ""
	@echo "MLflow & Visualization:"
	@echo "  make mlflow        - Start MLflow UI server"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean         - Remove cached files and artifacts"
	@echo "  make clean-data    - Remove generated data files"

# Installation
install:
	pip install -r requirements.txt

setup:
	python -m venv venv
	./venv/Scripts/activate && pip install -r requirements.txt
	python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('maxent_ne_chunker'); nltk.download('words'); nltk.download('vader_lexicon')"
	@echo "Setup complete! Activate venv with: venv\\Scripts\\activate"

# Data generation
generate-data:
	python data_generator.py --output data/sample_df.csv --num_records 1000

# Model training
run-lda:
	@echo "Training LDA model..."
	python -c "from example_workflow import run_lda_workflow; run_lda_workflow()"

run-kmeans:
	@echo "Training K-means model..."
	python -c "from example_workflow import run_kmeans_workflow; run_kmeans_workflow()"

run-bert:
	@echo "Training BERTopic model..."
	python -c "from example_workflow import run_bert_workflow; run_bert_workflow()"

run-all: run-lda run-kmeans run-bert
	@echo "All models trained successfully!"

run-pipeline:
	@echo "Running complete modeling pipeline..."
	python example_workflow.py

# Testing
test:
	pytest tests/ -v --tb=short

test-coverage:
	pytest tests/ --cov=. --cov-report=html
	@echo "Coverage report generated in htmlcov/index.html"

# Code quality
lint:
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

format:
	black . --line-length 120
	isort . --profile black

# MLflow
mlflow:
	@echo "Starting MLflow UI at http://localhost:5000"
	mlflow ui --backend-store-uri ./mlruns

# Cleanup
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -delete
	rm -rf htmlcov/

clean-data:
	rm -rf modelling_data/*
	rm -rf data/temp_*.csv
	@echo "Temporary data files removed"

clean-all: clean clean-data
	rm -rf mlruns/
	@echo "All generated files removed"

# Development
dev-install: install
	pip install pytest pytest-cov flake8 black isort ipython jupyter

notebook:
	jupyter notebook

# Docker (if using containerization)
docker-build:
	docker build -t topic-modeling-system .

docker-run:
	docker run -p 5000:5000 -v $(pwd)/mlruns:/app/mlruns topic-modeling-system
