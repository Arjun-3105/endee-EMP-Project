import httpx
from typing import List
from app.core.config import settings

class EmbeddingClient:
    """Wrapper for OpenRouter embeddings API."""
    def __init__(self):
        self.api_key = settings.OPENROUTER_API_KEY
        self.model = settings.EMBEDDING_MODEL
        self.base_url = "https://openrouter.ai/api/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": settings.PROJECT_NAME,
            "Content-Type": "application/json"
        }

    async def get_embedding(self, text: str) -> List[float]:
        """Fetch vector embedding from OpenRouter."""
        async with httpx.AsyncClient() as client:
            payload = {
                "model": self.model,
                "input": text
            }
            resp = await client.post(
                f"{self.base_url}/embeddings",
                headers=self.headers,
                json=payload,
                timeout=30.0
            )
            
            resp.raise_for_status()
            data = resp.json()
            return data["data"][0]["embedding"]

embedding_client = EmbeddingClient()
