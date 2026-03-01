import time
import math
import json
import httpx
from typing import List, Dict, Any, Optional
from app.core.config import settings
from app.core.endee_client import endee_client
from app.core.embedding_client import embedding_client
from app.models.schemas import MemoryEvent, MemoryQuery

class MemoryService:
    def __init__(self):
        self.index_name = "emp_v2"
        self._embedding_dim = None
        
    async def initialize_index(self):
        """Creates the Endee index if it doesn't exist."""
        try:
            info = await endee_client.get_index_info(self.index_name)
            print(f"Index '{self.index_name}' already exists: {info}")
        except Exception:
            # Dynamically detect embedding dimension from the model
            dim = await self._get_embedding_dim()
            result = await endee_client.create_index(self.index_name, dim=dim)
            print(f"Index '{self.index_name}' created (dim={dim}): {result}")

    async def _get_embedding_dim(self) -> int:
        """Fetch one embedding to determine the vector dimension."""
        if self._embedding_dim:
            return self._embedding_dim
        vec = await embedding_client.get_embedding("dimension probe")
        self._embedding_dim = len(vec)
        print(f"Detected embedding dimension: {self._embedding_dim}")
        return self._embedding_dim

    async def add_memory(self, text: str, tags: List[str] = None) -> MemoryEvent:
        """Vectorizes and upserts a new memory event."""
        import uuid
        
        memory = MemoryEvent(
            id=str(uuid.uuid4()),
            text=text,
            timestamp=int(time.time()),
            tags=tags or []
        )
        
        # Get embedding
        vector = await embedding_client.get_embedding(text)
        
        # Insert to Endee
        success = await endee_client.insert_memory(self.index_name, memory, vector)
        if not success:
            raise RuntimeError(f"Failed to insert memory {memory.id} into Endee")
        return memory

    def _time_decay_score(self, semantic_score: float, memory_time: int, current_time: int, decay_factor: float) -> float:
        """
        Adjusts the semantic score based on how old the memory is.
        Recent memories get a slight boost or decay less.
        Using exponential decay based on days passed.
        """
        days_old = (current_time - memory_time) / (60 * 60 * 24)
        if days_old < 0:
            days_old = 0
            
        # score = semantic_score * e^(-decay_factor * days_old)
        time_weight = math.exp(-decay_factor * days_old)
        return semantic_score * time_weight

    async def search_memories(self, query: MemoryQuery) -> List[Dict[str, Any]]:
        """Finds memories, applies metadata filters, and performs time-aware re-ranking."""
        vector = await embedding_client.get_embedding(query.query)
        
        # Build Endee filters (array format)
        filters = None
        if query.tags_filter:
            # Endee Category filter format: [{"tags": {"$in": ["tag1", "tag2"]}}]
            filters = [{"tags": {"$in": query.tags_filter}}]
            
        # Semantic Search via Endee (returns parsed list of dicts)
        results = await endee_client.search(self.index_name, vector, limit=query.limit * 2, filters=filters)
        
        current_time = int(time.time())
        reranked_results = []
        
        for hit in results:
            sem_score = hit.get("similarity", 0.0)
            
            meta = hit.get("metadata", {})
            mem_time = meta.get("timestamp", 0)
            
            # Apply time decay
            final_score = self._time_decay_score(sem_score, mem_time, current_time, query.time_decay_factor)
            
            hit["_semantic_score"] = sem_score
            hit["_final_score"] = final_score
            reranked_results.append(hit)
            
        # Re-rank by final score descending
        reranked_results.sort(key=lambda x: x["_final_score"], reverse=True)
        
        # Return top N
        return reranked_results[:query.limit]

    async def find_related_memories(self, memory_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Memory recommendations logic via secondary similarity retrieval."""
        # 1. Fetch original memory vector
        data = await endee_client.get_vector(self.index_name, memory_id)
        
        if not data or not data.get("vector"):
            return []
            
        # 2. Search using this vector, exclude self post-query
        results = await endee_client.search(self.index_name, data["vector"], limit=limit + 1)
        
        related = []
        for hit in results:
            if hit["id"] != memory_id:
                related.append(hit)
                
        return related[:limit]

memory_service = MemoryService()
