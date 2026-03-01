# Episodic Memory Platform (EMP)

The **Episodic Memory Platform (EMP)** is a production-style AI backend designed to model user knowledge as time-stamped semantic memory events. It leverages the high-performance **Endee** vector database for metadata-aware semantic search, time-aware re-ranking, and episodic Retrieval-Augmented Generation (RAG).

## Problem Statement

Modern LLM applications often struggle with "context fragmentation" or simply lack a coherent, time-aware memory of past user interactions. Generic "chat with your data" systems rely on naive semantic similarity (e.g., top-K cosine distance), which completely ignores:
1. When a memory occurred (temporal context).
2. The overarching "episode" or chronological theme tying multiple memories together.
3. Metadata categorizations (e.g., extracting intent before querying).

**EMP solves this by treating memory not just as text, but as a time-stamped, metadata-rich event.** By grouping retrieved memories into temporal "episodes" before passing them to the LLM, the model generates responses that are fundamentally grounded in the user's personal timeline.

## Why a Vector Database is Required

Vector databases are essential here because memory retrieval is inherently semantic. When a user asks, *"What did we decide about the architecture?"*, keyword searches will fail if the memory states, *"We are going to structure the backend using Domain-Driven Design."* 

We need a system that can:
- **Understand Meaning**: Convert text into dense mathematical vectors (embeddings) to measure conceptual proximity.
- **Filter by Metadata**: Rapidly narrow down the search space using categorical tags (e.g., `tag: "architecture"`) before doing the heavy vector math.
- **Scale**: Handle thousands or millions of distinct memory events in milliseconds.

## Internal Usage of Endee

**Endee** is incredibly central to this platform. It relies on Endee's highly optimized C++ core using SIMD instructions (AVX2/NEON) to achieve extreme performance.

### Schema & Data Flow
1. **Ingestion**: When a memory is inserted, the text is vectorized locally or via an API (OpenRouter embeddings). The vector is stored in Endee alongside metadata: `text`, `timestamp` (numeric integer), and `tags` (string list).
2. **Filtering**: EMP uses Endee's robust JSON-based filtering (e.g., `{$in: [...]}`). Endee's Pre-Filtering architecture executes these tag filters first (using RoaringBitmaps), guaranteeing fast retrieval.
3. **Retrieval Logic**: EMP queries Endee with the semantic vector to fetch the top `K` most relevant memories matching the metadata filters. Endee seamlessly switches to a brute-force exact match if the filtered subset is very small, bypassing HNSW graph overhead.
4. **Time-Aware Ranking**: After Endee returns the semantic top `K`, EMP applies an exponential decay function based on the `timestamp` metadata. A memory from 5 minutes ago will rank higher than an equally relevant memory from 5 months ago.

## Architecture

The system uses a clean, modular Python backend:

- **FastAPI**: Provides the asynchronous REST API.
- **Endee HTTP Client**: A dedicated wrapper to orchestrate Endee index creation, upserts, and filtered queries.
- **Embedding & LLM Clients**: Connects to OpenRouter to fetch text embeddings (`nvidia/llama-nemotron-embed...`) and generate strict, grounded chat responses (`google/gemma-3...`).
- **Memory Service**: Manages Endee interactions, ingestion, metadata preparation, and the time-decay algorithm.
- **Agent Service**: Analyzes incoming query intents (`recall`, `summarize`, `recommend`), applies chronological clustering to form "Context Episodes", and formats the strict grounding LLM prompt.

## Setup Instructions

### 1. Requirements
Ensure you have Python 3.10+ installed and the **Endee Vector Database** running locally on port `8080`.

### 2. Environment Variables
Create a `.env` file in the root directory:
```bash
ENDEE_HOST=http://localhost:8080
ENDEE_AUTH_TOKEN=
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### 3. Installation
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

pip install fastapi uvicorn httpx pydantic pydantic-settings
```

### 4. Running the Server
```bash
uvicorn app.main:app --reload
```
The API will be available at `http://localhost:8000`.

## Example Usage

You can interact with the API directly using `curl` or by writing a simple client script. 

**1. Ingesting a Memory**
```bash
curl -X POST "http://localhost:8000/api/memory/add" \
     -H "Content-Type: application/json" \
     -d '{"text": "I set up the Endee database for the memory platform.", "tags": ["tech"]}'
```

**2. Querying the Agent**
```bash
curl -X POST "http://localhost:8000/api/agent/ask" \
     -H "Content-Type: application/json" \
     -d '{"user_input": "What did I do today regarding the database?", "intent": "recall"}'
```
