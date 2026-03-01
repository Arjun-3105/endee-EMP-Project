import httpx
import msgpack
import json
import zlib
from typing import List, Dict, Any, Optional
from app.core.config import settings
from app.models.schemas import MemoryEvent

class EndeeClient:
    """
    Wrapper for Endee Vector Database REST API.
    
    Key protocol notes (from Endee C++ source):
    - Insert accepts JSON with fields: id, vector, meta (string), filter (JSON string)
    - Search returns msgpack-encoded ResultSet: [{similarity, id, meta, filter, norm, vector}]
    - Vector/get is POST (not GET) and returns msgpack
    - Filter format for search: a JSON-stringified array like '[{"tags":{"$in":["tech"]}}]'
    """
    def __init__(self):
        self.base_url = settings.ENDEE_HOST
        self.headers = {
            "Content-Type": "application/json"
        }
        if settings.ENDEE_AUTH_TOKEN:
            self.headers["Authorization"] = settings.ENDEE_AUTH_TOKEN
            
    async def create_index(self, index_name: str, dim: int, metric: str = "cosine"):
        """Create a new index for storing memories."""
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.base_url}/api/v1/index/create",
                headers=self.headers,
                json={
                    "index_name": index_name,
                    "dim": dim,
                    "space_type": metric
                }
            )
            return resp.text

    async def insert_memory(self, index_name: str, memory: MemoryEvent, vector: List[float]):
        """
        Upsert a vectorized memory event with metadata using msgpack.
        
        Using MsgPack bypasses a JSON-parsing bug in Endee's C++ backend
        where stringified metadata is silently dropped.
        """
        meta_dict = {
            "text": memory.text,
            "timestamp": memory.timestamp,
            "tags": memory.tags
        }
        meta_bytes = json.dumps(meta_dict).encode("utf-8")
        
        filter_list = []
        if memory.tags:
            filter_list.append({"tags": {"$in": memory.tags}})
        filter_list.append({"timestamp": {"$eq": memory.timestamp}})
        filter_str = json.dumps(filter_list)
        
        # HybridVectorObject: [id, meta, filter, norm, vector, sparse_ids, sparse_values]
        data = [
            [
                memory.id,            # id
                meta_bytes,           # meta (bytes)
                filter_str,           # filter (string)
                0.0,                  # norm (Endee recomputes this for cosine DBs)
                vector,               # dense vector
                [],                   # sparse_ids
                []                    # sparse_values
            ]
        ]
        
        packed = msgpack.packb(data, use_bin_type=True)
        
        headers = self.headers.copy()
        headers["Content-Type"] = "application/msgpack"
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/v1/index/{index_name}/vector/insert",
                headers=headers,
                content=packed
            )
            if resp.status_code != 200:
                print(f"Insert failed: {resp.status_code} {resp.text}")
            return resp.status_code == 200

    async def search(self, index_name: str, query_vector: List[float], limit: int = 5, filters: Optional[List[Dict]] = None) -> List[Dict[str, Any]]:
        """
        Semantic search with optional metadata filtering.
        Returns a parsed list of results from Endee's msgpack response.
        
        Each result: {id, similarity, meta (dict), filter (str), norm, vector}
        """
        payload: Dict[str, Any] = {
            "vector": query_vector,
            "k": limit
        }
        if filters:
            # Endee expects filter as a JSON string of an array
            payload["filter"] = json.dumps(filters)
            
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/v1/index/{index_name}/search",
                headers=self.headers,
                json=payload
            )
            
            if resp.status_code != 200:
                print(f"Search failed: {resp.status_code} {resp.text}")
                return []
                
            # Endee returns msgpack-encoded ResultSet
            # ResultSet = { results: [VectorResult] }
            # VectorResult fields (in order): similarity, id, meta, filter, norm, vector
            raw = msgpack.unpackb(resp.content, raw=False)
            
            results = []
            raw_results = raw if isinstance(raw, list) else raw.get("results", raw) if isinstance(raw, dict) else []
            
            # Handle the msgpack array format (positional tuple from MSGPACK_DEFINE)
            for item in raw_results:
                if isinstance(item, (list, tuple)):
                    # Positional: [similarity, id, meta_bytes, filter_str, norm, vector]
                    meta_bytes = item[2] if len(item) > 2 else b""
                    meta_dict = {}
                    if meta_bytes:
                        try:
                            if isinstance(meta_bytes, bytes):
                                meta_dict = json.loads(meta_bytes.decode("utf-8"))
                            elif isinstance(meta_bytes, str):
                                meta_dict = json.loads(meta_bytes)
                        except Exception:
                            meta_dict = {"raw": str(meta_bytes)}
                    
                    results.append({
                        "similarity": item[0] if len(item) > 0 else 0.0,
                        "id": item[1] if len(item) > 1 else "",
                        "metadata": meta_dict,
                        "filter": item[3] if len(item) > 3 else "",
                        "norm": item[4] if len(item) > 4 else 0.0,
                        "vector": item[5] if len(item) > 5 else []
                    })
                elif isinstance(item, dict):
                    # Named dict format
                    meta_bytes = item.get("meta", b"")
                    meta_dict = {}
                    if meta_bytes:
                        try:
                            if isinstance(meta_bytes, bytes):
                                meta_dict = json.loads(meta_bytes.decode("utf-8"))
                            elif isinstance(meta_bytes, str):
                                meta_dict = json.loads(meta_bytes)
                        except Exception:
                            meta_dict = {"raw": str(meta_bytes)}
                    
                    results.append({
                        "similarity": item.get("similarity", 0.0),
                        "id": item.get("id", ""),
                        "metadata": meta_dict,
                        "filter": item.get("filter", ""),
                        "norm": item.get("norm", 0.0),
                        "vector": item.get("vector", [])
                    })
                    
            return results

    async def get_vector(self, index_name: str, vector_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single vector by ID. Endee uses POST with JSON body, returns msgpack."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/v1/index/{index_name}/vector/get",
                headers=self.headers,
                json={"id": vector_id}
            )
            
            if resp.status_code != 200:
                return None
                
            raw = msgpack.unpackb(resp.content, raw=False)
            
            # HybridVectorObject: [id, meta, filter, norm, vector, sparse_ids, sparse_values]
            if isinstance(raw, (list, tuple)):
                return {
                    "id": raw[0] if len(raw) > 0 else "",
                    "vector": raw[4] if len(raw) > 4 else [],
                }
            elif isinstance(raw, dict):
                return {
                    "id": raw.get("id", ""),
                    "vector": raw.get("vector", []),
                }
            return None

    async def get_index_info(self, index_name: str):
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{self.base_url}/api/v1/index/{index_name}/info",
                headers=self.headers
            )
            resp.raise_for_status()
            return resp.json()

endee_client = EndeeClient()
