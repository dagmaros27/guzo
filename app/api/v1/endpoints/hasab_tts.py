from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from app.services.hasab_service import hasab_service
from pydantic import BaseModel

router = APIRouter()

class HasabTTSRequest(BaseModel):
    text: str
    language: str = "amh"
    speaker: str = "hanna"

@router.post("/tts/hasab/convert")
async def convert_text_to_speech_hasab(request: HasabTTSRequest):
    """
    Convert text to speech using Hasab AI.
    Returns audio content (likely mp3/wav).
    """
    try:
        audio_content = await hasab_service.text_to_speech(
            request.text, 
            language=request.language, 
            speaker=request.speaker
        )
        return Response(content=audio_content, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
