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
        self._user_id = "default"
        self._embedding_dim = None
        self._initialized_indexes = set()

    @property
    def index_name(self) -> str:
        """Per-user Endee index: emp_{user_id}"""
        clean = self._user_id.lower().replace(" ", "_")
        return f"emp_{clean}"

    def set_user(self, user_id: str):
        """Switch the active user context."""
        self._user_id = user_id if user_id else "default"

    async def initialize_index(self):
        """Creates the Endee index for the current user if it doesn't exist."""
        idx = self.index_name
        if idx in self._initialized_indexes:
            return
        # Always ensure we know the embedding dimension
        if not self._embedding_dim:
            await self._get_embedding_dim()
        try:
            info = await endee_client.get_index_info(idx)
            print(f"Index '{idx}' already exists: {info}")
        except Exception:
            result = await endee_client.create_index(idx, dim=self._embedding_dim)
            print(f"Index '{idx}' created (dim={self._embedding_dim}): {result}")
        self._initialized_indexes.add(idx)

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
        await self.initialize_index()
        
        memory = MemoryEvent(
            id=str(uuid.uuid4()),
            text=text,
            timestamp=int(time.time()),
            tags=tags or []
        )
        
        vector = await embedding_client.get_embedding(text)
        
        success = await endee_client.insert_memory(self.index_name, memory, vector)
        if not success:
            raise RuntimeError(f"Failed to insert memory {memory.id} into Endee")
        return memory

    def _time_decay_score(self, semantic_score: float, memory_time: int, current_time: int, decay_factor: float) -> float:
        days_old = (current_time - memory_time) / (60 * 60 * 24)
        if days_old < 0:
            days_old = 0
        time_weight = math.exp(-decay_factor * days_old)
        return semantic_score * time_weight

    async def search_memories(self, query: MemoryQuery) -> List[Dict[str, Any]]:
        """Finds memories, applies metadata filters, and performs time-aware re-ranking."""
        await self.initialize_index()
        vector = await embedding_client.get_embedding(query.query)
        
        filters = None
        if query.tags_filter:
            filters = [{"tags": {"$in": query.tags_filter}}]
            
        results = await endee_client.search(self.index_name, vector, limit=query.limit * 2, filters=filters)
        
        current_time = int(time.time())
        reranked_results = []
        
        for hit in results:
            sem_score = hit.get("similarity", 0.0)
            meta = hit.get("metadata", {})
            mem_time = meta.get("timestamp", 0)
            final_score = self._time_decay_score(sem_score, mem_time, current_time, query.time_decay_factor)
            hit["_semantic_score"] = sem_score
            hit["_final_score"] = final_score
            reranked_results.append(hit)
            
        reranked_results.sort(key=lambda x: x["_final_score"], reverse=True)
        return reranked_results[:query.limit]

    async def find_related_memories(self, memory_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Memory recommendations logic via secondary similarity retrieval."""
        await self.initialize_index()
        data = await endee_client.get_vector(self.index_name, memory_id)
        
        if not data or not data.get("vector"):
            return []
            
        results = await endee_client.search(self.index_name, data["vector"], limit=limit + 1)
        
        related = []
        for hit in results:
            if hit["id"] != memory_id:
                related.append(hit)
                
        return related[:limit]

    async def wander_memories(self) -> Dict[str, Any]:
        """Picks a random memory and returns its closest and farthest neighbors."""
        await self.initialize_index()
        import random
        
        dummy = [0.1] * self._embedding_dim
        results = await endee_client.search(self.index_name, dummy, limit=50)
        
        if len(results) < 4:
            return {"anchor": None, "closest": [], "farthest": []}
            
        anchor = random.choice(results)
        
        if not anchor.get("vector"):
            anchor_data = await endee_client.get_vector(self.index_name, anchor["id"])
            if not anchor_data or not anchor_data.get("vector"):
                return {"anchor": None, "closest": [], "farthest": []}
            anchor_vec = anchor_data["vector"]
        else:
            anchor_vec = anchor["vector"]
            
        wander_results = await endee_client.search(self.index_name, anchor_vec, limit=50)
        
        filtered = [r for r in wander_results if r["id"] != anchor["id"]]
        
        closest = filtered[:3]
        farthest = filtered[-3:]
        farthest.reverse()
        
        anchor.pop("vector", None)
        for r in closest + farthest:
            r.pop("vector", None)
            
        return {
            "anchor": anchor,
            "closest": closest,
            "farthest": farthest
        }

    async def get_recent_memories(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent memories natively."""
        await self.initialize_index()
        dummy_vector = [0.1] * self._embedding_dim
        results = await endee_client.search(self.index_name, dummy_vector, limit=limit)
        return results

    async def get_all_memories_3d(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve memories and project vectors to 2D via PCA."""
        await self.initialize_index()
        
        dummy_vector = [0.1] * self._embedding_dim
        results = await endee_client.search(self.index_name, dummy_vector, limit=limit)
        
        # Endee search doesn't return dense vectors, fetch them individually
        valid_results = []
        vectors = []
        for r in results:
            vec_data = await endee_client.get_vector(self.index_name, r["id"])
            if vec_data and vec_data.get("vector") and len(vec_data["vector"]) == self._embedding_dim:
                vectors.append(vec_data["vector"])
                valid_results.append(r)
        
        if len(vectors) < 3:
            for r in valid_results:
                r["x"], r["y"] = 0.0, 0.0
            return valid_results
            
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            projected = pca.fit_transform(vectors)
            
            for i, r in enumerate(valid_results):
                r["x"] = float(projected[i][0])
                r["y"] = float(projected[i][1])
                r.pop("vector", None)
                
            return valid_results
        except Exception as e:
            print(f"PCA projection failed: {e}")
            return []

memory_service = MemoryService()
