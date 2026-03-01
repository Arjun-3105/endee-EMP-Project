from fastapi import APIRouter, HTTPException, Depends, Body, BackgroundTasks, UploadFile, File, Header
from typing import List, Dict, Any, Optional
import base64

from app.models.schemas import MemoryEvent, MemoryQuery, AgentRequest, AgentResponse, ContextEpisode
from app.services.memory_service import memory_service
from app.services.agent_service import agent_service
from app.core.llm_client import llm_client

router = APIRouter()

async def get_user_id(x_user_id: Optional[str] = Header(default="default")):
    """Dependency: extracts user identity from X-User-Id header."""
    uid = x_user_id if x_user_id else "default"
    memory_service.set_user(uid)
    return uid

@router.post("/memory/reflect")
async def trigger_reflection(background_tasks: BackgroundTasks, user_id: str = Depends(get_user_id)):
    """Triggers a background job to consolidate recent memories into an insight vector."""
    try:
        # Capture current user for background task
        current_user = user_id
        async def _reflect():
            memory_service.set_user(current_user)
            await agent_service.run_memory_reflection()
        background_tasks.add_task(_reflect)
        return {"status": "accepted", "message": "Memory reflection started in background."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/memory/add", response_model=MemoryEvent)
async def add_memory(text: str = Body(..., embed=True), tags: List[str] = Body(default=[], embed=True), user_id: str = Depends(get_user_id)):
    """Ingests a new memory event into the Episodic Memory Platform."""
    try:
        memory = await memory_service.add_memory(text, tags)
        return memory
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/memory/image", response_model=MemoryEvent)
async def add_image_memory(file: UploadFile = File(...), user_id: str = Depends(get_user_id)):
    """Uploads an image, gets a description from vision LLM, and stores it as a memory."""
    try:
        contents = await file.read()
        b64_img = base64.b64encode(contents).decode("utf-8")
        
        description = await llm_client.analyze_image(b64_img)
        
        memory = await memory_service.add_memory(
            text=f"[Visual Memory] {description}",
            tags=["image", "visual"]
        )
        return memory
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/memory/query", response_model=List[Dict[str, Any]])
async def query_memories(query: MemoryQuery, user_id: str = Depends(get_user_id)):
    """Raw semantic search with time-aware re-ranking."""
    try:
        results = await memory_service.search_memories(query)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/agent/ask", response_model=AgentResponse)
async def ask_agent(request: AgentRequest, user_id: str = Depends(get_user_id)):
    """Lightweight Agentic Flow: Intent -> Retrieval -> Episodic Grouping -> Grounded RAG."""
    try:
        intent = request.intent
        if not intent:
            intent = await agent_service.analyze_intent(request.user_input)
            
        limit = 15 if intent == 'summarize' else 5
        
        m_query = MemoryQuery(query=request.user_input, limit=limit)
        memories = await memory_service.search_memories(m_query)
        
        episodes = agent_service.group_into_episodes(memories)
        
        response_text = await agent_service.generate_grounded_response(request.user_input, episodes, intent)
        
        return AgentResponse(
            response=response_text,
            episodes_used=episodes
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/memory/{memory_id}/recommend", response_model=List[Dict[str, Any]])
async def recommend_memories(memory_id: str, user_id: str = Depends(get_user_id)):
    """Secondary retrieval: finds conceptually related memories."""
    try:
        related = await memory_service.find_related_memories(memory_id)
        return related
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/memory/all", response_model=List[Dict[str, Any]])
async def get_all_memories_3d(user_id: str = Depends(get_user_id)):
    """Retrieves all recent memories projected down to 3D for visualization."""
    try:
        memories_3d = await memory_service.get_all_memories_3d(limit=100)
        return memories_3d
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/memory/wander", response_model=Dict[str, Any])
async def wander_memories(user_id: str = Depends(get_user_id)):
    """Returns a random memory along with its closest and farthest semantic neighbors."""
    try:
        wander_data = await memory_service.wander_memories()
        return wander_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
