
import os
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

class FoodClassifier:
    def __init__(self):
        self.model_path = os.path.join(os.path.dirname(__file__), '../models/food_classifier')
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                print(f"Loading food classification model from {self.model_path}...")
                self.processor = ViTImageProcessor.from_pretrained(self.model_path)
                self.model = ViTForImageClassification.from_pretrained(self.model_path)
                self.model.eval()
                print("Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.model = None
        else:
            print(f"Model not found at {self.model_path}. Please train the model first.")
            self.model = None

    def predict(self, image_file):
        """
        Args:
            image_file: file-like object or path to image
        Returns:
            dict: {"label": str, "score": float}
        """
        if self.model is None:
            return {"error": "Model not loaded. Please train the model first."}

        try:
            image = Image.open(image_file).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            score, class_idx = torch.max(probs, dim=1)
            
            label = self.model.config.id2label[class_idx.item()]
            confidence = score.item()
            
            return {
                "label": label,
                "confidence": confidence
            }
        except Exception as e:
            return {"error": str(e)}

food_classifier = FoodClassifier()
