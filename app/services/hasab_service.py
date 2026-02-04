import httpx
from fastapi import HTTPException, status
from app.core.config import settings

class HasabService:
    def __init__(self):
        self.api_key = settings.HASABAI_KEY
        self.base_url = settings.HASAB_API_BASE_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json"
        }

    async def transcribe_audio(
        self, 
        file_content: bytes, 
        filename: str, 
        source_lang: str = "amh", 
        target_lang: str = "eng",
        translate: str = "true"
    ) -> dict:
        url = f"{self.base_url}/upload-audio"
        
        data = {
            "translate": translate,
            "summarize": "false",
            "language": target_lang,
            "transcribe": "true",
            "timestamps": "false",
            "source_language": source_lang,
            "is_meeting": "false"
        }
        
        files = {
            "audio": (filename, file_content, "audio/mpeg")
        }

        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(url, headers=self.headers, data=data, files=files, timeout=60.0)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                # Log error here if logger was set up
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=f"Hasab AI API Error: {e.response.text}"
                )
            except httpx.RequestError as e:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Failed to connect to Hasab AI: {str(e)}"
                )

    async def text_to_speech(self, text: str, language: str = "amh", speaker: str = "hanna") -> bytes:
        url = f"{self.base_url}/tts/synthesize"
        
        data = {
            "text": text,
            "language": language,
            "speaker_name": speaker
        }
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(url, headers=self.headers, json=data, timeout=60.0)
                response.raise_for_status()
                return response.content
            except httpx.HTTPStatusError as e:
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=f"Hasab AI TTS Error: {e.response.text}"
                )
            except httpx.RequestError as e:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Failed to connect to Hasab AI: {str(e)}"
                )

        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(url, headers=self.headers, data=data, files=files, timeout=60.0)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                # Log error here if logger was set up
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=f"Hasab AI API Error: {e.response.text}"
                )
            except httpx.RequestError as e:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Failed to connect to Hasab AI: {str(e)}"
                )

hasab_service = HasabService()
