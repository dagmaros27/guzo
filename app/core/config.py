from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Tourist Guide Backend"
    API_V1_STR: str = "/api/v1"
    HASABAI_KEY: str
    HASAB_API_BASE_URL: str = "https://api.hasab.co/api"
    ELEVENLABS_API_KEY: str
    ELEVENLABS_VOICE_ID: str
    
    class Config:
        env_file = ".env"

settings = Settings()
