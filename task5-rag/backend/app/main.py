"""FastAPI app. Run: uvicorn app.main:app --reload --port 8000"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .models import ChatRequest, ChatResponse
from .rag import LLMError, RagEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "engine"):  # tests inject their own engine
        app.state.engine = RagEngine(get_settings())  # loads the embedding model + BM25 index once
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="Indian Financial News RAG", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health(request: Request) -> dict:
        engine: RagEngine = request.app.state.engine
        return {"status": "ok" if engine.chunks else "empty", "llm": f"{s.llm_provider}:{s.llm_model}", **engine.stats()}

    # Plain `def` on purpose: retrieval and LLM calls block, so FastAPI runs them in its thread pool.
    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request) -> ChatResponse:
        engine: RagEngine = request.app.state.engine
        if not engine.chunks:
            raise HTTPException(503, "The archive is empty. Run `python -m app.scrape` then `python -m app.index`.")
        try:
            return engine.chat(req.message.strip(), req.history, req.filters)
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc
        except Exception as exc:
            log.exception("chat failed")
            raise HTTPException(502, "The language model call failed. Check the API key and model name.") from exc

    # Optional single-process deploy: serve the built React app from the same server.
    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()
