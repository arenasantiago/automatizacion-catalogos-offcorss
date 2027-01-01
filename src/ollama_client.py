"""Cliente HTTP unificado para Ollama (`/api/tags` y `/api/chat` con Structured Outputs).

Centraliza healthcheck, limpieza de JSON, auto-ajuste de `num_ctx`, fallback HTTP 400
y recuperación ante truncado (`done_reason == "length"` / `EOF while parsing`) para
evitar duplicación entre `vlm_inference.py` y `review_models.py`.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, List, Optional, Tuple, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
DEFAULT_TIMEOUT_SEC = 600
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 900
DEFAULT_REPEAT_PENALTY = 1.15

_CTX_EXCEEDED_RE = re.compile(
    r"request\s*\((\d+)\s*tokens\)\s*exceeds\s+the\s+available\s+context\s+size",
    re.IGNORECASE,
)


def check_ollama_health(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = 5,
    get_fn: Callable = requests.get,
) -> bool:
    """Verifica que el servidor local de Ollama responda y tenga el modelo disponible."""
    try:
        resp = get_fn(f"{ollama_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(m == model or m.startswith(f"{model}:") for m in models)
    except requests.RequestException:
        return False


def extract_json_text(raw_content: str) -> str:
    """Extrae el bloque JSON aunque el modelo incluya fences markdown o texto introductorio."""
    text = raw_content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    if not text.startswith("{") and "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}")
        if end > start:
            text = text[start : end + 1].strip()
    return text


def compute_needed_num_ctx(error_text: str, current_ctx: int, num_predict: int) -> Optional[int]:
    """Si Ollama reporta que el request excede num_ctx, calcula un nuevo contexto suficiente."""
    match = _CTX_EXCEEDED_RE.search(error_text)
    if not match:
        return None
    req_tokens = int(match.group(1))
    needed = req_tokens + num_predict + 512
    rounded = ((needed + 511) // 512) * 512
    capped = min(16384, max(current_ctx + 1024, rounded))
    return capped if capped > current_ctx else None


def call_ollama_structured_chat(
    messages: List[dict],
    schema_model: Type[TModel],
    model: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    temperature: float = 0.05,
    top_p: float = 0.85,
    top_k: int = 20,
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
    keep_alive: str = "15m",
    use_json_schema: bool = True,
    format_schema_model: Optional[Type[BaseModel]] = None,
    post_fn: Callable = requests.post,
) -> Tuple[TModel, float]:
    """Ejecuta `/api/chat` en Ollama con JSON Schema, auto-ajuste de contexto y reintentos."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    schema_source = format_schema_model or schema_model
    active_format: object = schema_source.model_json_schema() if use_json_schema else "json"
    active_num_ctx = max(num_ctx, DEFAULT_NUM_CTX)
    active_num_predict = num_predict

    def _make_payload(fmt: object, call_msgs: List[dict], ctx: int, pred: int) -> dict:
        return {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "format": fmt,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repeat_penalty": repeat_penalty,
                "num_ctx": ctx,
                "num_predict": pred,
            },
            "messages": call_msgs,
        }

    last_error: Optional[Exception] = None
    last_raw_content = ""
    start_time = time.perf_counter()

    for attempt in range(1, max_retries + 2):
        try:
            call_messages = list(messages)
            if attempt > 1 and last_error is not None:
                if last_raw_content:
                    call_messages.append({"role": "assistant", "content": last_raw_content[:1200]})
                call_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"ERROR EN TU RESPUESTA ANTERIOR: {last_error}\n"
                            "Devuelve únicamente el JSON completo, compacto (sin saltos de línea innecesarios) y cerrado correctamente."
                        ),
                    }
                )

            response = post_fn(
                endpoint,
                json=_make_payload(active_format, call_messages, active_num_ctx, active_num_predict),
                timeout=timeout,
            )
            if response.status_code == 400:
                needed_ctx = compute_needed_num_ctx(
                    response.text, active_num_ctx, active_num_predict
                )
                if needed_ctx is not None:
                    active_num_ctx = needed_ctx
                    response = post_fn(
                        endpoint,
                        json=_make_payload(active_format, call_messages, active_num_ctx, active_num_predict),
                        timeout=timeout,
                    )
            if response.status_code == 400 and active_format != "json":
                err_lower = response.text.lower()
                if "format" in err_lower or "schema" in err_lower or "json" in err_lower:
                    active_format = "json"
                    response = post_fn(
                        endpoint,
                        json=_make_payload("json", call_messages, active_num_ctx, active_num_predict),
                        timeout=timeout,
                    )

            if not response.ok:
                detail = response.text.strip()[:400]
                raise ValueError(f"Ollama devolvió HTTP {response.status_code}: {detail}")

            body = response.json()
            raw_content = body.get("message", {}).get("content", "")
            last_raw_content = raw_content
            if not raw_content:
                raise ValueError("Ollama devolvió una respuesta vacía en message.content.")

            if body.get("done_reason") == "length":
                active_num_predict = min(2048, active_num_predict + 450)

            cleaned = extract_json_text(raw_content)
            parsed = schema_model.model_validate_json(cleaned)
            elapsed = round(time.perf_counter() - start_time, 2)
            return parsed, elapsed
        except (requests.RequestException, json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if "EOF while parsing" in str(exc):
                active_num_predict = min(2048, active_num_predict + 450)
            if attempt <= max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Falló la inferencia local con Ollama ({model}) tras {max_retries + 1} intentos: {last_error}"
    ) from last_error
