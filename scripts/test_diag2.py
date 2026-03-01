import asyncio
import httpx

base_url = "http://localhost:8000/api"

async def test():
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Test raw memory query endpoint
        resp = await client.post(f"{base_url}/memory/query", json={
            "query": "What did we decide to use for LLM grounding?",
            "limit": 3
        })
        with open("test2.txt", "w", encoding="utf-8") as f:
            f.write(f"MEMORY_QUERY status={resp.status_code}\n")
            f.write(f"MEMORY_QUERY body={resp.text[:500]}\n\n")
        
        # Test agent/ask endpoint
        resp = await client.post(f"{base_url}/agent/ask", json={
            "user_input": "What did we decide to use for LLM grounding?",
            "intent": "recall"
        })
        with open("test2.txt", "a", encoding="utf-8") as f:
            f.write(f"AGENT_ASK status={resp.status_code}\n")
            f.write(f"AGENT_ASK body={resp.text[:1000]}\n")
    
    print("DONE")

asyncio.run(test())
