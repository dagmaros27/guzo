from fastapi import APIRouter
from app.api.v1.endpoints import transcription, tts, hasab_tts, food_classification

api_router = APIRouter()
api_router.include_router(transcription.router, tags=["transcription"])
api_router.include_router(tts.router, tags=["tts"])
api_router.include_router(hasab_tts.router, tags=["hasab_tts"])
api_router.include_router(food_classification.router, tags=["food_classification"])
