from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class MemoryEvent(BaseModel):
    id: str
    text: str
    timestamp: int = Field(description="Unix timestamp of the memory event")
    tags: List[str] = Field(default_factory=list, description="Categorical tags for filtering")
    
class MemoryQuery(BaseModel):
    query: str
    limit: int = 5
    tags_filter: Optional[List[str]] = None
    time_decay_factor: float = 0.1  # Influences how much recent memories are boosted

class ContextEpisode(BaseModel):
    episode_id: str
    time_range: str
    memories: List[MemoryEvent]
    summary: str
    
class AgentRequest(BaseModel):
    user_input: str
    intent: Optional[str] = None # 'recall', 'summarize', 'recommend'

class AgentResponse(BaseModel):
    response: str
    episodes_used: List[ContextEpisode]
