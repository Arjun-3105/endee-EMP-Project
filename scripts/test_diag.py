import asyncio
import httpx
import json
import sys

base_url = "http://localhost:8000/api"

async def test_flow():
    results = []
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Ingest Memories
        memories = [
            ("I learned how to use Endee vector database today for the Episodic Memory Platform.", ["tech", "endee"]),
            ("We decided to use OpenRouter for the LLM grounding because we need a good free model.", ["tech", "llm"]),
            ("Had pasta for lunch, it was pretty good but a bit salty.", ["personal", "food"]),
        ]
        
        for text, tags in memories:
            resp = await client.post(f"{base_url}/memory/add", json={"text": text, "tags": tags})
            results.append(f"INSERT status={resp.status_code}")
            if resp.status_code != 200:
                results.append(f"  ERROR: {resp.text[:200]}")

        # 2. Agent Recall
        resp = await client.post(f"{base_url}/agent/ask", json={
            "user_input": "What did we decide to use for LLM grounding?",
            "intent": "recall"
        }, timeout=60.0)
        results.append(f"RECALL status={resp.status_code}")
        if resp.status_code == 200:
            d = resp.json()
            results.append(f"  response_len={len(d.get('response',''))}")
            results.append(f"  episodes={len(d.get('episodes_used',[]))}")
            results.append(f"  response_preview={d.get('response','')[:300]}")
        else:
            results.append(f"  ERROR: {resp.text[:300]}")

        # 3. Agent Summarize
        resp = await client.post(f"{base_url}/agent/ask", json={
            "user_input": "Summarize my recent work.",
            "intent": "summarize"
        }, timeout=60.0)
        results.append(f"SUMMARIZE status={resp.status_code}")
        if resp.status_code == 200:
            d = resp.json()
            results.append(f"  response_len={len(d.get('response',''))}")
            results.append(f"  episodes={len(d.get('episodes_used',[]))}")
            results.append(f"  response_preview={d.get('response','')[:300]}")
        else:
            results.append(f"  ERROR: {resp.text[:300]}")

    # Write results
    with open("test_results.txt", "w", encoding="utf-8") as f:
        for r in results:
            f.write(r + "\n")
    print("INDEX_NAME = emp_test_diag2")
    print("DONE - see test_results.txt")

if __name__ == "__main__":
    asyncio.run(test_flow())
