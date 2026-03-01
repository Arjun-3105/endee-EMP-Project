from fastapi import APIRouter, HTTPException, Depends, Body
from typing import List, Dict, Any
from app.models.schemas import MemoryEvent, MemoryQuery, AgentRequest, AgentResponse, ContextEpisode
from app.services.memory_service import memory_service
from app.services.agent_service import agent_service

router = APIRouter()

@router.post("/memory/add", response_model=MemoryEvent)
async def add_memory(text: str = Body(..., embed=True), tags: List[str] = Body(default=[], embed=True)):
    """Ingests a new memory event into the Episodic Memory Platform."""
    try:
        memory = await memory_service.add_memory(text, tags)
        return memory
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/memory/query", response_model=List[Dict[str, Any]])
async def query_memories(query: MemoryQuery):
    """Raw semantic search with time-aware re-ranking."""
    try:
        results = await memory_service.search_memories(query)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/agent/ask", response_model=AgentResponse)
async def ask_agent(request: AgentRequest):
    """Lightweight Agentic Flow: Intent -> Retrieval -> Episodic Grouping -> Grounded RAG."""
    try:
        # 1. Intent Analysis
        intent = request.intent
        if not intent:
            intent = await agent_service.analyze_intent(request.user_input)
            
        # 2. Retrieval
        # Increase limit for summarize to get broader context, keep small for specific recall
        limit = 15 if intent == 'summarize' else 5
        
        m_query = MemoryQuery(query=request.user_input, limit=limit)
        memories = await memory_service.search_memories(m_query)
        
        # 3. Episodic Grouping
        episodes = agent_service.group_into_episodes(memories)
        
        # 4. Grounded Response
        response_text = await agent_service.generate_grounded_response(request.user_input, episodes, intent)
        
        return AgentResponse(
            response=response_text,
            episodes_used=episodes
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/memory/{memory_id}/recommend", response_model=List[Dict[str, Any]])
async def recommend_memories(memory_id: str):
    """Secondary retrieval: finds conceptually related memories."""
    try:
        related = await memory_service.find_related_memories(memory_id)
        return related
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
