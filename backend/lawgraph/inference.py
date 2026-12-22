"""Private vLLM endpoints. Reader credentials never leave the application."""

import json
import os

import numpy as np

LLM = "qwen3-8b"
EMBEDDING = "multilingual-e5-small"
DIMENSIONS = 384


def settings(service):
    if os.getenv("INFERENCE", "lite") != "vllm":
        return None
    if service not in ("llm", "embed"):
        raise ValueError("Unknown inference service")
    return {
        "base_url": f"http://{service}:8000/v1/",
        "trust_env": False,
        "timeout": 100,
    }


def embeddings(client, texts):
    response = client.post(
        "embeddings",
        json={
            "model": EMBEDDING,
            "input": texts,
            "encoding_format": "float",
            "truncate_prompt_tokens": 512,
        },
    )
    response.raise_for_status()
    rows = sorted(response.json()["data"], key=lambda item: item["index"])
    if [r["index"] for r in rows] != list(range(len(texts))):
        raise ValueError("Unexpected embedding indices")
    matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    if matrix.shape != (len(texts), DIMENSIONS):
        raise ValueError("Unexpected embedding dimensions")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding")
    return matrix / norms


def decision(prompt, payload, choices):
    return {
        "model": LLM,
        "max_tokens": 6,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"choice": choices},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }


def parse(response, choices):
    response.raise_for_status()
    value = response.json()["choices"][0]["message"]["content"].strip()
    if value not in choices:
        raise ValueError("Invalid choice")
    return value
