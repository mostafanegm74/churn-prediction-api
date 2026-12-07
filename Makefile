.PHONY: install train serve test lint format docker-build docker-run

install:
	pip install -e ".[dev]"

train:
	python -m churn.train

serve:
	uvicorn churn.api:app --reload

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

docker-build:
	docker build -t churn-prediction-api .

docker-run:
	docker run --rm -p 8000:8000 churn-prediction-api
