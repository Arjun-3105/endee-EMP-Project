import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App Settings
    PROJECT_NAME: str = "Episodic Memory Platform"
    
    # Endee Vector DB
    ENDEE_HOST: str = os.getenv("ENDEE_HOST", "http://localhost:8080")
    ENDEE_INDEX_NAME: str = "emp_memories"
    ENDEE_AUTH_TOKEN: str = os.getenv("ENDEE_AUTH_TOKEN", "")
    
    # OpenRouter API
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    
    # Models
    LLM_MODEL: str = "arcee-ai/trinity-mini:free"
    EMBEDDING_MODEL: str = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
    
    class Config:
        env_file = ".env"

settings = Settings()
