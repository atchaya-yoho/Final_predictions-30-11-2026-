from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_predict():
    response = client.post("/predict", json={"text": "I was charged twice"})
    assert response.status_code == 200
    assert "category" in response.json()

def test_empty_text():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422

def test_batch():
    response = client.post("/predict-batch", json={
        "texts": ["I was charged twice", "I cannot login"]
    })
    assert response.status_code == 200
    assert len(response.json()) == 2