import os
import secrets
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

MAX_BYTES = 8 * 1024**2
Kind = Literal["txt"]
Auth = Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=400)


def keys():
    values = tuple(
        os.environ[key] for key in ("USER_B_KEY", "USER_A_KEY", "INGEST_KEY")
    )
    if len(set(values)) != 3 or any(len(k) < 32 or not k.isascii() for k in values):
        raise RuntimeError(
            "Set three distinct API keys of at least 32 ASCII characters"
        )
    return values


def role(auth: Auth):
    for index, key in enumerate(keys()):
        if secrets.compare_digest(auth.credentials.encode(), key.encode()):
            return index
    raise HTTPException(401)


def reader(access: Annotated[int, Depends(role)]):
    if access not in (0, 1):
        raise HTTPException(403)
    return access


def editor(access: Annotated[int, Depends(role)]):
    if access != 2:
        raise HTTPException(403)


async def bounded(request: Request):
    result = bytearray()
    async for block in request.stream():
        if len(result) + len(block) > MAX_BYTES:
            raise HTTPException(413)
        result.extend(block)
    if not result:
        raise HTTPException(422)
    return bytes(result)
