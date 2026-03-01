import asyncio
import json
import sys
sys.path.insert(0, ".")

from app.core.embedding_client import embedding_client
from app.core.endee_client import endee_client
from app.services.memory_service import memory_service
from app.models.schemas import MemoryQuery

async def debug():
    results = []
    
    # 1. Check index info
    info = await endee_client.get_index_info("emp_memories")
    results.append(f"INDEX INFO: {json.dumps(info, indent=2)}")
    
    # 2. Direct Endee search
    vec = await embedding_client.get_embedding("What did we decide about LLM?")
    results.append(f"EMBEDDING DIM: {len(vec)}")
    
    raw = await endee_client.search("emp_memories", vec, limit=3)
    results.append(f"RAW SEARCH RESULTS COUNT: {len(raw)}")
    for i, r in enumerate(raw):
        results.append(f"  Result {i}: id={r.get('id','?')[:12]}, sim={r.get('similarity',0):.4f}")
        results.append(f"    metadata={json.dumps(r.get('metadata', {}))}")
    
    # 3. Test through memory_service
    mq = MemoryQuery(query="What did we decide about LLM?", limit=3)
    service_results = await memory_service.search_memories(mq)
    results.append(f"\nSERVICE SEARCH RESULTS COUNT: {len(service_results)}")
    for i, r in enumerate(service_results):
        results.append(f"  Result {i}: id={r.get('id','?')[:12]}, sem={r.get('_semantic_score',0):.4f}, final={r.get('_final_score',0):.4f}")
        meta = r.get("metadata", {})
        results.append(f"    text={meta.get('text', 'MISSING')[:100]}")
        results.append(f"    tags={meta.get('tags', 'MISSING')}")
    
    with open("debug_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    print("DONE - see debug_output.txt")

asyncio.run(debug())
