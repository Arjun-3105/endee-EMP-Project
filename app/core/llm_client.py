import httpx
from typing import List, Dict, Any
from app.core.config import settings
import json

class LLMClient:
    """Wrapper for OpenRouter API."""
    def __init__(self):
        self.api_key = settings.OPENROUTER_API_KEY
        self.model = settings.LLM_MODEL
        self.base_url = "https://openrouter.ai/api/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": settings.PROJECT_NAME,
            "Content-Type": "application/json"
        }

    async def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        """Call LLM for grounded generation."""
        async with httpx.AsyncClient() as client:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": temperature
            }
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=60.0
            )
            
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    async def analyze_image(self, base64_image: str) -> str:
        """Call a vision model to describe an image."""
        async with httpx.AsyncClient() as client:
            payload = {
                "model": "google/gemini-2.5-flash:free",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this image in a highly detailed paragraph so it can be stored as a vivid memory."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]
                    }
                ],
                "temperature": 0.4
            }
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=60.0
            )
            
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

llm_client = LLMClient()
