
from fastapi.testclient import TestClient
from app.main import app
from unittest.mock import patch
import io
from PIL import Image

client = TestClient(app)

def test_predict_food_no_model():
    # Create a dummy image
    file = io.BytesIO()
    image = Image.new('RGB', (100, 100), color='red')
    image.save(file, 'jpeg')
    file.name = 'test.jpg'
    file.seek(0)
    
    # We expect 503 if model is not loaded (which it isn't yet)
    response = client.post("/api/v1/predict-food", files={"file": ("test.jpg", file, "image/jpeg")})
    assert response.status_code == 503
    assert "Model not loaded" in response.json()["detail"]

@patch("app.services.food_classifier.food_classifier.predict")
def test_predict_food_mock(mock_predict):
    mock_predict.return_value = {"label": "Doro Wat", "confidence": 0.99}
    
    file = io.BytesIO()
    image = Image.new('RGB', (100, 100), color='red')
    image.save(file, 'jpeg')
    file.name = 'test.jpg'
    file.seek(0)
    
    response = client.post("/api/v1/predict-food", files={"file": ("test.jpg", file, "image/jpeg")})
    assert response.status_code == 200
    assert response.json() == {"label": "Doro Wat", "confidence": 0.99}
