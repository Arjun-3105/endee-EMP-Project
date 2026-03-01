import streamlit as st
import httpx
import json

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Episodic Memory Platform", page_icon="🧠", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }
    
    .main { background-color: #0e1117; }
    
    .memory-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #151923 100%);
        border: 1px solid #2a2f3e;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 10px;
    }
    .memory-card:hover { border-color: #4f8cff; }
    
    .score-badge {
        display: inline-block;
        background: linear-gradient(135deg, #4f8cff 0%, #6c5ce7 100%);
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .tag-badge {
        display: inline-block;
        background: #2a2f3e;
        color: #8892b0;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.7rem;
        margin-right: 4px;
    }
    
    .episode-box {
        background: #12161f;
        border-left: 3px solid #4f8cff;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    
    .header-gradient {
        background: linear-gradient(90deg, #4f8cff 0%, #6c5ce7 50%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown('<h1 class="header-gradient">🧠 Episodic Memory Platform</h1>', unsafe_allow_html=True)
st.caption("Powered by Endee Vector DB • OpenRouter LLM • Episodic RAG")

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Add Memory")
    mem_text = st.text_area("Memory text", placeholder="What happened today?", height=100)
    mem_tags = st.text_input("Tags (comma-separated)", placeholder="tech, personal")
    
    if st.button("💾 Save Memory", use_container_width=True, type="primary"):
        if mem_text.strip():
            tags = [t.strip() for t in mem_tags.split(",") if t.strip()] if mem_tags else []
            with st.spinner("Embedding & storing in Endee..."):
                try:
                    resp = httpx.post(f"{API_BASE}/memory/add", json={"text": mem_text, "tags": tags}, timeout=30.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Stored! ID: `{data['id'][:8]}...`")
                    else:
                        st.error(f"Error: {resp.text[:200]}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
        else:
            st.warning("Enter some text first.")
    
    st.divider()
    st.markdown("### Settings")
    intent = st.selectbox("Query Intent", ["auto", "recall", "summarize", "recommend"])

# --- Main Area ---
tab1, tab2 = st.tabs(["🤖 Agent Query", "🔍 Raw Search"])

with tab1:
    query = st.text_input("Ask your memory agent", placeholder="What did I work on recently?", key="agent_q")
    
    if st.button("Ask Agent", type="primary", key="agent_btn"):
        if query.strip():
            payload = {"user_input": query}
            if intent != "auto":
                payload["intent"] = intent
                
            with st.spinner("Searching Endee → Grouping episodes → Generating response..."):
                try:
                    resp = httpx.post(f"{API_BASE}/agent/ask", json=payload, timeout=60.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        
                        # Response
                        st.markdown("#### Response")
                        st.markdown(f'<div class="memory-card">{data["response"]}</div>', unsafe_allow_html=True)
                        
                        # Episodes
                        episodes = data.get("episodes_used", [])
                        if episodes:
                            st.markdown(f"#### Episodes Retrieved ({len(episodes)})")
                            for ep in episodes:
                                with st.expander(f"📖 {ep['time_range']} — {len(ep['memories'])} memories"):
                                    for mem in ep["memories"]:
                                        tags_html = "".join([f'<span class="tag-badge">{t}</span>' for t in mem.get("tags", [])])
                                        st.markdown(f'<div class="memory-card">{mem["text"]}<br>{tags_html}</div>', unsafe_allow_html=True)
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text[:300]}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

with tab2:
    search_q = st.text_input("Semantic search query", placeholder="Search memories...", key="search_q")
    col1, col2 = st.columns(2)
    with col1:
        limit = st.slider("Results", 1, 20, 5)
    with col2:
        tags_filter = st.text_input("Filter by tags", placeholder="tech, endee", key="search_tags")
    
    if st.button("Search Endee", key="search_btn"):
        if search_q.strip():
            payload = {"query": search_q, "limit": limit}
            if tags_filter.strip():
                payload["tags_filter"] = [t.strip() for t in tags_filter.split(",") if t.strip()]
                
            with st.spinner("Querying Endee with metadata filters + time-decay re-ranking..."):
                try:
                    resp = httpx.post(f"{API_BASE}/memory/query", json=payload, timeout=30.0)
                    if resp.status_code == 200:
                        results = resp.json()
                        if results:
                            for r in results:
                                meta = r.get("metadata", {})
                                sem = r.get("_semantic_score", 0)
                                final = r.get("_final_score", 0)
                                tags_html = "".join([f'<span class="tag-badge">{t}</span>' for t in meta.get("tags", [])])
                                st.markdown(f"""
                                <div class="memory-card">
                                    <div>{meta.get('text', 'N/A')}</div>
                                    <div style="margin-top:8px">
                                        <span class="score-badge">sim: {sem:.4f}</span>
                                        <span class="score-badge">final: {final:.4f}</span>
                                        {tags_html}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.info("No results found.")
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text[:300]}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
