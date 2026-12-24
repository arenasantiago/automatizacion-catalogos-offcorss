"""Módulo 3: Inferencia multimodal local con Ollama (qwen2.5vl:3b) y salida estructurada Pydantic."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, get_args

import requests
from pydantic import BaseModel, Field, ValidationError

from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    LineaCatalogo,
    ProductInputMetadata,
)

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
DEFAULT_TIMEOUT_SEC = 240
DEFAULT_VLM_IMAGE_MAX_SIZE = 280


class VLMCombinedOutput(BaseModel):
    """Contrato combinado que Ollama debe devolver en formato JSON estricto."""

    catalogo: CatalogCopy = Field(..., description="Texto comercial listo para e-commerce")
    metadata_enriquecida: EnrichedMetadata = Field(
        ..., description="Atributos y clasificación inferidos directamente desde la imagen"
    )


@dataclass
class VLMInferenceResult:
    """Resultado completo de la inferencia local con métricas de ejecución."""

    catalogo: CatalogCopy
    metadata_enriquecida: EnrichedMetadata
    modelo_usado: str
    tiempo_inferencia_seg: float


ALLOWED_LINEAS = ", ".join(get_args(LineaCatalogo))

SYSTEM_PROMPT = (
    "Eres especialista en catálogo digital de moda infantil OFFCORSS. "
    "Analiza la imagen y responde ÚNICAMENTE un JSON válido en español con esta estructura exacta:\n"
    '{"catalogo":{"nombre_comercial":"...","descripcion_corta":"1 a 2 frases",'
    '"atributos_destacados":["..."],"bullets":["3 a 5 bullets"]},'
    '"metadata_enriquecida":{"tipo_prenda":"...","linea":"...",'
    '"estilo":"...","ocasion_de_uso":"...","temporada":"...",'
    '"color_dominante":"...","colores_secundarios":["..."],"sugerencia_combinacion":"..."}}\n'
    f"Valores EXACTOS permitidos para `linea`: {ALLOWED_LINEAS}.\n"
    "Reglas: describe SOLO lo que ves en la imagen; si son 2 piezas usa 'Sets y conjuntos'; "
    "si es body con broches usa 'Body - one piece'; NUNCA inventes composición textil si no viene en el ERP; "
    "usa el color de CV como referencia principal."
)


def _build_user_prompt(
    color_cv: ColorInfo,
    metadata: Optional[ProductInputMetadata] = None,
) -> str:
    """Construye el prompt de usuario con datos confiables de CV y ERP sin sesgar atributos visuales."""
    lines = [
        "Analiza la imagen adjunta y genera la ficha comercial y la metadata enriquecida.",
        f"- Color dominante medido por CV (referencia objetiva): {color_cv.nombre_aproximado} ({color_cv.hex}).",
    ]
    if metadata is not None:
        if metadata.genero_base:
            lines.append(f"- Segmento / género (ERP): {metadata.genero_base}.")
        if metadata.rango_edad_base:
            lines.append(f"- Rango de edad (ERP): {metadata.rango_edad_base}.")
        if metadata.composicion_base:
            lines.append(
                f"- Composición textil real (ERP, úsala si aporta valor): {metadata.composicion_base}."
            )
        else:
            lines.append("- Composición textil: NO provista (no inventes porcentajes de tela).")

    lines.append(
        "Recuerda: describe con precisión las prendas visibles, tipo de manga, estampados o detalles "
        "y devuelve estrictamente el JSON solicitado."
    )
    return "\n".join(lines)


def check_ollama_health(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = 5,
) -> bool:
    """Verifica que el servidor local de Ollama responda y tenga el modelo disponible."""
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(m == model or m.startswith(f"{model}:") for m in models)
    except requests.RequestException:
        return False


def _extract_json_text(raw_content: str) -> str:
    """Limpia posibles bloques markdown ```json ... ``` si el modelo los llegara a incluir."""
    text = raw_content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def run_vlm_inference(
    image_base64: str,
    color_cv: ColorInfo,
    metadata: Optional[ProductInputMetadata] = None,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 2,
    keep_alive: str = "10m",
) -> VLMInferenceResult:
    """Invoca Ollama local (/api/chat) con Structured Outputs y valida contra Pydantic."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": keep_alive,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_ctx": 1024,
            "num_predict": 420,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_user_prompt(color_cv=color_cv, metadata=metadata),
                "images": [image_base64],
            },
        ],
    }

    last_error: Optional[Exception] = None
    start_time = time.perf_counter()

    for attempt in range(1, max_retries + 2):
        try:
            response = requests.post(endpoint, json=payload, timeout=timeout)
            response.raise_for_status()
            body = response.json()
            raw_content = body.get("message", {}).get("content", "")
            if not raw_content:
                raise ValueError("Ollama devolvió una respuesta vacía en message.content.")

            cleaned = _extract_json_text(raw_content)
            parsed = VLMCombinedOutput.model_validate_json(cleaned)
            elapsed = round(time.perf_counter() - start_time, 2)

            return VLMInferenceResult(
                catalogo=parsed.catalogo,
                metadata_enriquecida=parsed.metadata_enriquecida,
                modelo_usado=model,
                tiempo_inferencia_seg=elapsed,
            )
        except (requests.RequestException, json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt <= max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Falló la inferencia local con Ollama ({model}) tras {max_retries + 1} intentos: {last_error}"
    ) from last_error


if __name__ == "__main__":
    import argparse
    from src.ingestion import ingest_image, load_metadata
    from src.vision_cv import extract_dominant_color

    parser = argparse.ArgumentParser(
        description="Inferencia multimodal local con Ollama (qwen2.5vl:3b)"
    )
    parser.add_argument(
        "--sku",
        type=str,
        default=None,
        help="SKU específico a evaluar (por defecto evalúa todos los de metadata_input.json)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Modelo de Ollama a usar (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    if not check_ollama_health(model=args.model):
        raise SystemExit(
            f"Ollama no responde en {DEFAULT_OLLAMA_URL} o falta el modelo '{args.model}'. "
            f"Verifica con: ollama list"
        )

    base_dir = Path("data/input")
    productos = load_metadata(base_dir / "metadata_input.json")
    if args.sku:
        productos = [p for p in productos if p.sku == args.sku]
        if not productos:
            raise SystemExit(f"No se encontró el SKU '{args.sku}' en metadata_input.json")

    for producto in productos:
        print(f"=== Procesando {producto.sku} ({producto.image_file}) ===")
        ingested_cv = ingest_image(base_dir / producto.image_file)
        color_cv = extract_dominant_color(ingested_cv.image)
        # Para CPU sin GPU dedicada, enviar 384px al VLM reduce 4x los tokens visuales de Qwen2.5-VL
        ingested_vlm = ingest_image(
            base_dir / producto.image_file, max_size=DEFAULT_VLM_IMAGE_MAX_SIZE
        )
        result = run_vlm_inference(
            image_base64=ingested_vlm.base64_str,
            color_cv=color_cv,
            metadata=producto,
            model=args.model,
        )
        print(f"Modelo: {result.modelo_usado} | Tiempo: {result.tiempo_inferencia_seg}s")
        print(
            json.dumps(
                {
                    "catalogo": result.catalogo.model_dump(),
                    "metadata_enriquecida": result.metadata_enriquecida.model_dump(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print()
