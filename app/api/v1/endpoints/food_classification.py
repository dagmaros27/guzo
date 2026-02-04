
from fastapi import APIRouter, File, UploadFile, HTTPException
from app.services.food_classifier import food_classifier

router = APIRouter()

@router.post("/predict-food")
async def predict_food(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    result = food_classifier.predict(file.file)
    
    if "error" in result:
        # If the model is simply not loaded, we might want to return 503 or 400.
        # But if it's an actual error during processing, 500.
        if "Model not loaded" in result["error"]:
             raise HTTPException(status_code=503, detail=result["error"])
        raise HTTPException(status_code=500, detail=result["error"])
        
    return result
