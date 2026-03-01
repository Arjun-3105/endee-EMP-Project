import asyncio
import httpx
import msgpack
import json
import sys
sys.path.insert(0, ".")

from app.core.config import settings
from app.core.embedding_client import embedding_client

async def debug():
    vec = await embedding_client.get_embedding("Testing msgpack insertion explicitly")
    
    headers = {
        "Content-Type": "application/msgpack"
    }
    if settings.ENDEE_AUTH_TOKEN:
        headers["Authorization"] = settings.ENDEE_AUTH_TOKEN
    
    meta_dict = {"text": "Msgpack test", "timestamp": 1234567, "tags": ["test_msgpack"]}
    meta_bytes = json.dumps(meta_dict).encode("utf-8")
    
    filter_str = json.dumps([{"tags": ["test_msgpack"]}])
    
    # Pack as a list of lists representing std::vector<HybridVectorObject>
    data = [
        [
            "msgpack-test-001",    # id (string)
            meta_bytes,            # meta (bytes)
            filter_str,            # filter (string)
            0.0,                   # norm (float, endee recomputes this for cosine but we must send it)
            vec,                   # vector (list of floats)
            [],                    # sparse_ids (list of ints)
            []                     # sparse_values (list of floats)
        ]
    ]
    
    packed = msgpack.packb(data, use_bin_type=True)
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{settings.ENDEE_HOST}/api/v1/index/emp_memories/vector/insert",
            headers=headers,
            content=packed
        )
        print(f"Insert status: {resp.status_code}")
        print(f"Insert body: {resp.text[:200]}")
        
        # Verify it got saved correctly
        headers_get = {"Content-Type": "application/json"}
        if settings.ENDEE_AUTH_TOKEN:
            headers_get["Authorization"] = settings.ENDEE_AUTH_TOKEN
            
        resp2 = await client.post(
            f"{settings.ENDEE_HOST}/api/v1/index/emp_memories/vector/get",
            headers=headers_get,
            json={"id": "msgpack-test-001"}
        )
        print(f"\nGet status: {resp2.status_code}")
        if resp2.status_code == 200:
            raw = msgpack.unpackb(resp2.content, raw=True)
            print(f"  Field 1 (meta): len={len(raw[1])}, val={raw[1][:100]}")
            print(f"  Field 2 (filter): len={len(raw[2])}, val={raw[2][:100]}")

asyncio.run(debug())
