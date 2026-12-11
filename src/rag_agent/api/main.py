"""FastAPI serving layer: /ingest, /chat (JSON or SSE streaming), /health, /metrics."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from rag_agent import __version__
from rag_agent.config import get_settings
from rag_agent.observability import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    configure_langsmith,
    request_id_var,
    setup_logging,
)
from rag_agent.service import RAGService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    configure_langsmith(settings)
    app.state.service = RAGService(settings)
    yield


app = FastAPI(title="Hybrid RAG + LangGraph LLMOps API", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = request_id_var.set(rid)
    endpoint = request.url.path
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        if endpoint != "/metrics":
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
            REQUEST_COUNT.labels(endpoint=endpoint, method=request.method, status=str(status)).inc()
        request_id_var.reset(token)


def service(request: Request) -> RAGService:
    return request.app.state.service


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = "default"
    prompt_version: str | None = None
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    route: str | None
    grounded: bool | None
    sources: list[dict[str, Any]]
    cached: bool
    latency_ms: float


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    svc = service(request)
    return {
        "status": "ok",
        "version": __version__,
        "index_ready": svc.index_ready,
        "chunks": len(svc.chunks),
        "model": svc.settings.llm_model,
        "embedding_model": svc.settings.embedding_model,
        "prompts": svc.prompts.list(),
        "cache_hit_rate": round(svc.cache.hit_rate, 4) if svc.cache else None,
    }


@app.post("/ingest")
async def ingest(request: Request, files: Annotated[list[UploadFile], File()]) -> dict[str, Any]:
    svc = service(request)
    upload_dir = svc.settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        if not f.filename:
            continue
        target = upload_dir / f.filename.replace("/", "_")
        with target.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(target)
    if not saved:
        raise HTTPException(status_code=400, detail="no files uploaded")
    result = await run_in_threadpool(svc.ingest, saved)
    return result.__dict__


@app.post("/chat", response_model=None)
async def chat(request: Request, body: ChatRequest) -> ChatResponse | StreamingResponse:
    svc = service(request)
    if body.prompt_version is not None:
        try:
            svc.prompts.get("rag_answer", body.prompt_version)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=f"unknown prompt version: {exc}") from exc

    if body.stream:

        async def event_stream() -> AsyncIterator[str]:
            async for event in svc.astream(body.question, body.thread_id, body.prompt_version):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = await run_in_threadpool(svc.ask, body.question, body.thread_id, body.prompt_version)
    return ChatResponse(**result.__dict__)


@app.get("/prompts")
def prompts(request: Request) -> dict[str, Any]:
    reg = service(request).prompts
    return {
        name: {"versions": vers, "default": reg.default_version(name)} for name, vers in reg.list().items()
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
