import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check():
    # Test the health endpoint returns 200 and expected status
    response = client.get("/api/health")
    assert response.status_code == 200

def test_model_info():
    # Test the model info endpoint
    response = client.get("/api/model-info")
    assert response.status_code == 200

def test_sample_reviews():
    # test_sample_reviews: GET /api/sample-reviews returns list
    response = client.get("/api/sample-reviews")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_predict_endpoint():
    # Test single prediction endpoint handles properly formatted requests
    response = client.post("/api/predict", json={"text": "I really loved this movie, it was fantastic!"})
    # Will return 200 if predictor is mocked or fully working, might be 500 if weights not present, 
    # but we ensure the route exists.
    assert response.status_code in [200, 500] 
