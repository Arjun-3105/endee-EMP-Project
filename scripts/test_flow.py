import asyncio
import httpx
import json

base_url = "http://localhost:8000/api"

async def test_flow():
    print("Starting EMP Test Flow...")

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Ingest Memories
        print("\n--- 1. Ingesting Memories ---")
        memories = [
            ("I learned how to use Endee vector database today for the Episodic Memory Platform.", ["tech", "endee"]),
            ("We decided to use OpenRouter for the LLM grounding because we need a good free model.", ["tech", "llm"]),
            ("Had pasta for lunch, it was pretty good but a bit salty.", ["personal", "food"]),
            ("The episodic grouping logic clusters memories that occurred within 24 hours of each other.", ["architecture", "emp"]),
            ("I need to write the README documentation tomorrow to explain how Endee is used internally.", ["task", "docs"])
        ]
        
        memory_ids = []
        for text, tags in memories:
            resp = await client.post(
                f"{base_url}/memory/add",
                json={"text": text, "tags": tags}
            )
            print(f"  Status: {resp.status_code}")
            print(f"  Body: {resp.text[:200]}")
            if resp.status_code == 200:
                data = resp.json()
                print(f"  Added: {data.get('id')} - {text[:50]}...")
                memory_ids.append(data.get('id'))
            else:
                print(f"  FAILED: {resp.text[:300]}")

        # 2. Query Agent
        print("\n--- 2. Querying Agent (Recall Intent) ---")
        agent_req = {
            "user_input": "What did we decide to use for LLM grounding?",
            "intent": "recall"
        }
        resp = await client.post(f"{base_url}/agent/ask", json=agent_req, timeout=60.0)
        print(f"  Status: {resp.status_code}")
        print(f"  Body: {resp.text[:500]}")
        
        print("\n--- 3. Querying Agent (Summarize Intent) ---")
        agent_req = {
            "user_input": "Summarize my recent work on the new memory platform and what database we are using.",
            "intent": "summarize"
        }
        resp = await client.post(f"{base_url}/agent/ask", json=agent_req, timeout=60.0)
        print(f"  Status: {resp.status_code}")
        print(f"  Body: {resp.text[:500]}")

if __name__ == "__main__":
    asyncio.run(test_flow())
