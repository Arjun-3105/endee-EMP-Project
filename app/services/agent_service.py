from typing import List, Dict, Any
from app.core.llm_client import llm_client
from app.models.schemas import MemoryEvent, ContextEpisode, AgentResponse
import json

class AgentService:
    async def analyze_intent(self, user_query: str) -> str:
        """Determines if the user wants to 'recall', 'summarize', or 'recommend'."""
        prompt = f"""
        Analyze the following user query to a memory system.
        Classify the intent into exactly one of these categories:
        - 'recall': Asking for specific facts, past events, or details.
        - 'summarize': Asking for a broad overview of a time period or topic.
        - 'recommend': Asking for related thoughts, ideas, or what to think about next.
        
        Respond ONLY with the category name string.
        Query: "{user_query}"
        """
        response = await llm_client.generate_response(
            system_prompt="You are an intent classification engine.",
            user_prompt=prompt,
            temperature=0.0
        )
        intent = response.strip().lower()
        if intent not in ['recall', 'summarize', 'recommend']:
            return 'recall' # Default fallback
        return intent

    def group_into_episodes(self, memories: List[Dict[str, Any]]) -> List[ContextEpisode]:
        """
        Groups raw memory hits into coherent episodes based on time proximity.
        (Simple chronological clustering).
        """
        if not memories:
            return []
            
        # Parse into MemoryEvent objects and sort chronologically
        events = []
        for m in memories:
            meta = m.get("metadata", {})
            events.append(MemoryEvent(
                id=m["id"],
                text=meta.get("text", ""),
                timestamp=meta.get("timestamp", 0),
                tags=meta.get("tags", [])
            ))
            
        events.sort(key=lambda e: e.timestamp)
        
        episodes = []
        current_episode = []
        import uuid
        from datetime import datetime
        
        # Group memories if they are within 24 hours of each other
        TIME_THRESHOLD = 60 * 60 * 24 
        
        for e in events:
            if not current_episode:
                current_episode.append(e)
            else:
                last_event = current_episode[-1]
                if e.timestamp - last_event.timestamp <= TIME_THRESHOLD:
                    current_episode.append(e)
                else:
                    # Finalize episode
                    episodes.append(self._create_episode_model(current_episode))
                    current_episode = [e]
                    
        if current_episode:
            episodes.append(self._create_episode_model(current_episode))
            
        return episodes
        
    def _create_episode_model(self, events: List[MemoryEvent]) -> ContextEpisode:
        import uuid
        from datetime import datetime
        start_time = datetime.fromtimestamp(events[0].timestamp).strftime("%Y-%m-%d %H:%M:%S")
        end_time = datetime.fromtimestamp(events[-1].timestamp).strftime("%Y-%m-%d %H:%M:%S")
        
        summary = f"An episode containing {len(events)} memories between {start_time} and {end_time}."
        return ContextEpisode(
            episode_id=str(uuid.uuid4()),
            time_range=f"{start_time} to {end_time}" if start_time != end_time else start_time,
            memories=events,
            summary=summary
        )

    async def generate_grounded_response(self, user_query: str, episodes: List[ContextEpisode], intent: str) -> str:
        """Generates an LLM response strictly grounded in the retrieved episodes."""
        
        episode_texts = []
        for idx, ep in enumerate(episodes):
            mem_bullets = "\n".join([f"- [{m.timestamp}] {m.text}" for m in ep.memories])
            episode_texts.append(f"Episode {idx+1} ({ep.time_range}):\n{mem_bullets}")
            
        context_str = "\n\n".join(episode_texts)
        
        system_prompt = """
        You are the Episodic Memory Platform (EMP) Agent.
        Your job is to answer the user's query strictly based on the provided memory episodes.
        If the context does not contain the answer, say "I don't have a memory of that."
        Do not make up facts. Reference the time or episodes if relevant.
        """
        
        user_prompt = f"""
        User Query: {user_query}
        Intent Detected: {intent}
        
        Retrieved Memory Episodes:
        {context_str}
        
        Please provide a grounded response.
        """
        
        return await llm_client.generate_response(system_prompt, user_prompt, temperature=0.3)

    async def run_memory_reflection(self) -> dict:
        """Background job: Consolidates recent memories into a single high-level insight."""
        from app.services.memory_service import memory_service
        
        # 1. Fetch top 10 memories
        recent = await memory_service.get_recent_memories(limit=10)
        if len(recent) < 3:
            return {"status": "skipped", "reason": "Not enough memories for reflection"}
            
        texts = []
        for r in recent:
            if "metadata" in r and "text" in r["metadata"]:
                texts.append("- " + r["metadata"]["text"])
                
        mem_str = "\n".join(texts)
        
        # 2. Ask LLM to synthesize
        system = "You are an AI performing memory consolidation (like dreaming). Read the user's isolated short-term memories and synthesize a single profound, 1-2 sentence realization, lesson, or insight about their current state of mind or activities."
        prompt = f"Recent Memories:\n{mem_str}\n\nWhat is the overarching insight?"
        
        insight = await llm_client.generate_response(system, prompt, temperature=0.7)
        
        # 3. Store the insight back into Endee
        await memory_service.add_memory(insight, ["reflection", "insight"])
        
        return {"status": "success", "insight": insight}

agent_service = AgentService()
