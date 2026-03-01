from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.core.config import settings
from app.api.routes import router
from app.services.memory_service import memory_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: index init is now lazy per-user, so just log
    try:
        await memory_service.initialize_index()
    except Exception as e:
        print(f"[STARTUP] Index pre-init skipped: {e}")
    yield
    # Shutdown
    pass

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Episodic Memory Platform (EMP) with Endee Vector DB",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router, prefix="/api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
