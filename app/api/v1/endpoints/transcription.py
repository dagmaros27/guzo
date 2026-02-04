from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.hasab_service import hasab_service

router = APIRouter()

@router.post("/transcription/upload")
async def transcribe_audio(
    audio: UploadFile = File(...),
    source_lang: str = "amh",
    target_lang: str = "eng",
    translate: bool = True
):
    """
    Upload audio file to Hasab AI for transcription.
    """
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Filename is missing")
        
    # Read file content
    content = await audio.read()
    
    # Send to Hasab AI
    result = await hasab_service.transcribe_audio(
        content, 
        audio.filename,
        source_lang=source_lang,
        target_lang=target_lang,
        translate=str(translate).lower()
    )
    
    return result
