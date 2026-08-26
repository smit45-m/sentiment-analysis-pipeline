.PHONY: all install train serve test docker-build docker-run k8s-deploy clean

# all — install, train, serve
all: install train serve

install:
	# Install all required Python dependencies
	pip install -r requirements.txt

train:
	# Run the model training script
	python -m src.models.train

serve:
	# Start the FastAPI server locally
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	# Run pytest for all unit tests
	pytest tests/ -v

docker-build:
	# Build the Docker image
	docker build -t sentiment-pipeline .

docker-run:
	# Run the application using Docker Compose
	docker-compose up -d

k8s-deploy:
	# Deploy all Kubernetes manifests
	kubectl apply -f k8s/

clean:
	# Clean up cache files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
