from fastapi import APIRouter, HTTPException, Body
from fastapi.responses import Response
from app.services.elevenlabs_service import eleven_labs_service
from pydantic import BaseModel

router = APIRouter()

class TTSRequest(BaseModel):
    text: str

@router.post("/tts/convert")
async def convert_text_to_speech(request: TTSRequest):
    """
    Convert text to speech using Eleven Labs.
    Returns audio/mpeg content.
    """
    try:
        audio_content = await eleven_labs_service.text_to_speech(request.text)
        return Response(content=audio_content, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
