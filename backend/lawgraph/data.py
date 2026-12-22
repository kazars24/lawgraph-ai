import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from .common import Kind, Question, bounded, editor, keys, reader
from .extract import chunks, plain_text
from .inference import settings
from .store import Store

write_lock = Lock()
Level = Annotated[int, Depends(reader)]


@asynccontextmanager
async def lifespan(app):
    keys()
    config = settings("embed")
    encoder = httpx.Client(**config) if config else None
    try:
        store = Store(os.getenv("DB", "/store/text-v1.db"), encoder)
        store.seed(Path(os.getenv("DATA", "/data")))
        app.state.store = store
        yield
    finally:
        if encoder:
            encoder.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
def health():
    return {"ok": True, "embeddings_configured": app.state.store.encoder is not None}


@app.post("/search")
def search(request: Request, q: Question, level: Level):
    try:
        return request.app.state.store.search(q.question, level)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
        raise HTTPException(503, "Ошибка получения эмбеддингов") from None


class Traversal(Question):
    ids: list[str] = Field(min_length=1, max_length=2)


@app.post("/expand")
def expand(request: Request, q: Traversal, level: Level):
    return request.app.state.store.expand(q.ids, level, q.question)


def index(store, raw, title, access):
    if not write_lock.acquire(blocking=False):
        raise HTTPException(429)
    try:
        try:
            parts = chunks([(plain_text(raw), "text")])
        except ValueError:
            raise HTTPException(
                422, "Не удалось прочитать документ или превышен лимит"
            ) from None
        count = store.add(title, int(access == "restricted"), parts)
        return {"added": count, "methods": sorted({p[1] for p in parts})}
    finally:
        write_lock.release()


@app.post("/ingest", dependencies=[Depends(editor)])
async def ingest(
    request: Request,
    kind: Kind,
    access: Literal["public", "restricted"],
    title: str = Query(min_length=1, max_length=128),
):
    return await run_in_threadpool(
        index, request.app.state.store, await bounded(request), title, access
    )
