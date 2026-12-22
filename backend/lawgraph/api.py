import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .common import Auth, Kind, Question, bounded, editor, keys, reader
from .flow import graph
from .inference import EMBEDDING, LLM, settings


@asynccontextmanager
async def lifespan(app):
    keys()
    async with AsyncExitStack() as stack:

        async def client(url, timeout):
            return await stack.enter_async_context(
                httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False)
            )

        app.state.data = await client(os.getenv("DATA_URL", "http://data:8081"), 180)
        config = settings("llm")
        app.state.model = (
            await stack.enter_async_context(httpx.AsyncClient(**config))
            if config
            else None
        )
        yield


app = FastAPI(title="LawGraph AI", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def privacy(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    )
    return response


@app.exception_handler(httpx.HTTPError)
async def unavailable(request, exc):
    return JSONResponse(
        {"detail": "Ошибка поиска. Проверьте сервис данных и настройки vLLM."},
        status_code=503,
    )


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/app.js")
def javascript():
    return FileResponse(
        Path(__file__).with_name("app.js"), media_type="text/javascript"
    )


@app.get("/health")
async def health():
    response = await app.state.data.get("/health")
    response.raise_for_status()
    return {
        "ok": True,
        "llm": LLM if app.state.model else None,
        "embedding": EMBEDDING if response.json()["embeddings_configured"] else None,
    }


def headers(auth):
    return {"Authorization": "Bearer " + auth.credentials}


async def events(question, auth):
    context = {
        "data": app.state.data,
        "model": app.state.model,
        "headers": headers(auth),
    }
    async for update in graph.astream(
        question.model_dump(), context=context, stream_mode="updates"
    ):
        for name, state in update.items():
            yield ("result", state["result"]) if "result" in state else ("stage", name)


@app.post("/ask", dependencies=[Depends(reader)])
async def ask(q: Question, auth: Auth):
    async for event, value in events(q, auth):
        if event == "result":
            return value


@app.post("/stream", dependencies=[Depends(reader)])
async def stream(q: Question, auth: Auth):
    def send(event, value):
        return f"event: {event}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n"

    async def generate():
        try:
            async for event, value in events(q, auth):
                if event == "result":
                    for start in range(0, len(value["answer"]), 32):
                        yield send("delta", value["answer"][start : start + 32])
                yield send(event, value)
        except httpx.HTTPError:
            yield send(
                "error",
                "Ошибка поиска. Проверьте сервис данных и настройки vLLM.",
            )

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/ingest", dependencies=[Depends(editor)])
async def ingest(
    request: Request,
    auth: Auth,
    kind: Kind,
    access: Literal["public", "restricted"],
    title: str = Query(min_length=1, max_length=128),
):
    response = await app.state.data.post(
        "/ingest",
        headers=headers(auth),
        content=await bounded(request),
        params={"kind": kind, "access": access, "title": title},
    )
    return JSONResponse(response.json(), status_code=response.status_code)
