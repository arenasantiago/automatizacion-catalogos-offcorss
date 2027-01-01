"""Módulo 3: Inferencia multimodal local con Ollama (Structured Outputs en orden cognitivo).

Delega el transporte HTTP a `src/ollama_client.py` y la normalización/confianza a
`src/text_sanitizer.py`, manteniendo este módulo enfocado en prompts, preparación de
imágenes, orquestación de respaldo por confianza y refinamiento conversacional.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import requests
from PIL import Image
from pydantic import BaseModel, Field

from src.ingestion import encode_image_to_base64, resize_preserving_aspect
from src.ollama_client import (
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_URL,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_TIMEOUT_SEC,
    call_ollama_structured_chat,
    check_ollama_health as _base_check_ollama_health,
    compute_needed_num_ctx,
    extract_json_text,
)
from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    ExtractionConfidenceReport,
    GeneroCatalogo,
    ImageQualityCV,
    LineaCatalogo,
    PhotoAssessment,
    ProductInputMetadata,
    RangoEdadCatalogo,
    TipoManga,
    TipoTomaFoto,
    VisualClassifierPrior,
    ZoneSubsampleInfo,
)
from src.text_sanitizer import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    SPANISH_GARMENT_REPLACEMENTS,
    VLMCombinedOutput,
    compute_extraction_confidence,
    detect_output_quality_issues,
    normalize_spanish_fashion_text,
    sanitize_vlm_output,
)
from src.vision_cv import (
    analyze_three_zone_subsamples,
    build_three_zone_subsample_collage,
    smart_crop_garment,
)

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", "").strip()
# Qwen2.5-VL en Ollama escala cualquier imagen a mínimo 802.816 px (1.066 tokens visuales).
# Recorte inteligente de fondo + 672 px consume los MISMOS 1.066 tokens que 280 px pero sin perder nitidez.
DEFAULT_VLM_IMAGE_MAX_SIZE = 672
DEFAULT_SUBSAMPLE_TILE_SIZE = (140, 140)

# Re-exportaciones compatibles para pruebas e imports existentes
_compute_needed_num_ctx = compute_needed_num_ctx
_extract_json_text = extract_json_text
_sanitize_vlm_output = sanitize_vlm_output
_detect_output_quality_issues = detect_output_quality_issues


def check_ollama_health(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = 5,
) -> bool:
    """Verifica disponibilidad del servidor local de Ollama y del modelo solicitado."""
    return _base_check_ollama_health(
        ollama_url=ollama_url,
        model=model,
        timeout=timeout,
        get_fn=requests.get,
    )


class _VLMCatalogSchema(BaseModel):
    """Esquema estricto y conciso para textos comerciales y SEO rápidos en CPU."""

    nombre_comercial: str = Field(..., min_length=6)
    descripcion_corta: str = Field(..., min_length=15)
    atributos_destacados: List[str] = Field(..., min_length=3, max_length=4)
    bullets: List[str] = Field(..., min_length=3, max_length=4)
    palabras_clave_seo: List[str] = Field(..., min_length=4, max_length=5)


class _VLMEnrichedSchema(BaseModel):
    """Esquema estricto sin defaults para que el VLM infiera todos los atributos visuales."""

    tipo_prenda: str = Field(..., min_length=3)
    linea: LineaCatalogo
    es_conjunto: bool
    piezas_detectadas: List[str] = Field(..., min_length=1, max_length=5)
    genero_sugerido: GeneroCatalogo
    rango_edad_sugerido: RangoEdadCatalogo
    tipo_manga: TipoManga
    tipo_cuello: str = Field(..., min_length=2)
    silueta_fit: str = Field(..., min_length=2)
    estampado_patron: str = Field(..., min_length=2)
    detalles_visibles: List[str] = Field(..., min_length=2, max_length=6)
    estilo: str = Field(..., min_length=2)
    ocasion_de_uso: str = Field(..., min_length=2)
    temporada: str = Field(..., min_length=2)
    color_dominante: str = Field(..., min_length=2)
    colores_secundarios: List[str]
    sugerencia_combinacion: str = Field(..., min_length=6)
    confianza_modelo: float = Field(..., ge=0.0, le=1.0)


class _VLMPhotoSchema(BaseModel):
    """Esquema estricto y conciso para la evaluación visual e-commerce de la fotografía."""

    tipo_toma: TipoTomaFoto
    encuadre: str = Field(..., min_length=3)
    fondo_limpio: bool
    calidad_ecommerce: Literal["ALTA", "MEDIA", "BAJA"]
    observaciones: List[str] = Field(..., min_length=1, max_length=2)


class VLMRequestSchema(BaseModel):
    """JSON Schema en orden cognitivo: observar -> clasificar prenda -> evaluar foto -> redactar copy."""

    observacion_visual: str = Field(..., min_length=10, max_length=200)
    metadata_enriquecida: _VLMEnrichedSchema
    evaluacion_foto: _VLMPhotoSchema
    catalogo: _VLMCatalogSchema


@dataclass
class VLMInferenceResult:
    """Resultado completo de la inferencia local con métricas de ejecución y confianza."""

    catalogo: CatalogCopy
    metadata_enriquecida: EnrichedMetadata
    evaluacion_foto: PhotoAssessment
    modelo_usado: str
    tiempo_inferencia_seg: float
    confianza_extraccion: Optional[ExtractionConfidenceReport] = None


@dataclass
class PreparedVLMImages:
    """Imágenes preparadas para VLM: vista nítida recortada de fondo + tira opcional de 3 submuestreos."""

    primary_base64: str
    subsample_collage_base64: Optional[str]
    zones_info: List[ZoneSubsampleInfo]
    primary_size: Tuple[int, int]
    collage_size: Optional[Tuple[int, int]]


def prepare_vlm_image_bundle(
    img: Image.Image,
    max_size: int = DEFAULT_VLM_IMAGE_MAX_SIZE,
    include_three_zone_subsamples: bool = False,
    tile_size: Tuple[int, int] = DEFAULT_SUBSAMPLE_TILE_SIZE,
    compute_zone_subsamples: bool = True,
) -> PreparedVLMImages:
    """Prepara la foto optimizada (recorte de fondo + 672px) y las métricas CV de 3 zonas.

    La tira visual de 3 recortes solo se codifica cuando `include_three_zone_subsamples=True`
    (ej. respaldo de baja confianza o refinamiento explícito), evitando lentitud en CPU.
    """
    cropped = smart_crop_garment(img)
    primary_img = resize_preserving_aspect(cropped, max_size=max_size)
    primary_b64 = encode_image_to_base64(primary_img, quality=90)

    collage_b64: Optional[str] = None
    collage_size: Optional[Tuple[int, int]] = None
    zones_info: List[ZoneSubsampleInfo] = []

    if include_three_zone_subsamples:
        collage_img, zones_info = build_three_zone_subsample_collage(
            img=img,
            tile_size=tile_size,
        )
        collage_b64 = encode_image_to_base64(collage_img, quality=88)
        collage_size = collage_img.size
    elif compute_zone_subsamples:
        zones_info, _ = analyze_three_zone_subsamples(img=img)

    return PreparedVLMImages(
        primary_base64=primary_b64,
        subsample_collage_base64=collage_b64,
        zones_info=zones_info,
        primary_size=primary_img.size,
        collage_size=collage_size,
    )


SYSTEM_PROMPT = (
    "Catalogador senior OFFCORSS (Colombia). Sigue el orden exacto del JSON: "
    "1) observacion_visual (1 frase literal de lo que ves), 2) metadata_enriquecida, 3) evaluacion_foto, 4) catalogo.\n"
    "Responde SOLO JSON compacto 100% en ESPAÑOL (prohibido inglés como jumpsuit, hoodie, t-shirt, polo neck, playtime).\n"
    "Reglas:\n"
    "- Respeta las señales de alta confianza de Color CV y del clasificador FashionCLIP cuando coincidan con la imagen.\n"
    "- Una prenda -> es_conjunto=false, piezas_detectadas=[1 prenda], linea exacta (body -> 'Body - one piece', vestido -> 'Vestidos').\n"
    "- Solo marca es_conjunto=true y linea='Sets y conjuntos' si ves claramente 2+ prendas separadas.\n"
    "- Cero alucinaciones: describe SOLO lo visible; NO inventes botones, bolsillos, piezas ni composición textil sin ERP.\n"
    "- catalogo coherente con metadata_enriquecida: nombre_comercial descriptivo (no 'OFFCORSS'), descripcion_corta de 1 frase, "
    "palabras_clave_seo de 1-3 palabras sin comas.\n"
    "- Colores en español (nunca HEX). estilo = moda real (Casual/Clásico/Urbano/Deportivo, nunca 'Prenda sola').\n"
    "- Body de bebé -> rango_edad_sugerido='0-24 meses', genero Bebé niño/niña.\n"
    "- tipo_toma='con modelo' SOLO si hay una persona; si no, 'fondo plano / prenda sola'. confianza_modelo honesta (0-1)."
)


def _format_palette_for_prompt(color_cv: ColorInfo) -> str:
    if not color_cv.paleta:
        return f"{color_cv.nombre_aproximado} ({color_cv.porcentaje_dominante:.1f}%)"
    return ", ".join(
        f"{swatch.nombre_aproximado} ({swatch.porcentaje:.1f}%)"
        for swatch in color_cv.paleta
    )


def _build_user_prompt(
    color_cv: ColorInfo,
    metadata: Optional[ProductInputMetadata] = None,
    calidad_cv: Optional[ImageQualityCV] = None,
    zone_subsamples: Optional[Sequence[ZoneSubsampleInfo]] = None,
    has_subsample_collage: bool = False,
    visual_prior: Optional[VisualClassifierPrior] = None,
) -> str:
    """Construye un prompt compacto para minimizar tokens en CPU sin perder señal visual."""
    lines = [
        "Analiza la foto de prenda OFFCORSS y genera la ficha JSON.",
        f"Color CV: {color_cv.nombre_aproximado} ({color_cv.porcentaje_dominante:.1f}%) | Paleta: {_format_palette_for_prompt(color_cv)}.",
    ]
    if visual_prior is not None:
        clip_bits = [
            f"prenda={visual_prior.tipo_prenda_top} ({visual_prior.confianza_prenda:.0%}, linea='{visual_prior.linea_sugerida}')",
            f"es_conjunto={visual_prior.es_conjunto} ({visual_prior.confianza_conjunto:.0%})",
            f"manga='{visual_prior.tipo_manga}' ({visual_prior.confianza_manga:.0%})",
            f"toma='{visual_prior.tipo_toma}' ({visual_prior.confianza_toma:.0%})",
            f"edad='{visual_prior.rango_edad_sugerido}' ({visual_prior.confianza_edad:.0%})",
        ]
        lines.append("Clasificador FashionCLIP local: " + " | ".join(clip_bits) + ".")
    if zone_subsamples:
        zonas_txt = ", ".join(
            f"{z.zona}={z.color_dominante}({z.porcentaje_dominante:.0f}%)"
            for z in zone_subsamples
        )
        lines.append(f"Zonas CV: {zonas_txt}.")
    if has_subsample_collage:
        lines.append("Imagen 2 = tira 3 recortes (superior, media, inferior).")
    if calidad_cv is not None:
        lines.append(
            f"Foto CV: {calidad_cv.resolucion}, fondo_uniforme={'sí' if calidad_cv.fondo_uniforme else 'no'}, calidad={calidad_cv.nivel_calidad}."
        )

    has_erp = metadata is not None and metadata.has_erp_metadata()
    if has_erp and metadata is not None:
        erp_bits: List[str] = []
        if metadata.genero_base:
            erp_bits.append(f"género={metadata.genero_base}")
        if metadata.rango_edad_base:
            erp_bits.append(f"edad={metadata.rango_edad_base}")
        if metadata.composicion_base:
            erp_bits.append(f"composición={metadata.composicion_base}")
        if erp_bits:
            lines.append("Apoyo ERP: " + ", ".join(erp_bits) + ".")
    else:
        lines.append("Modo: SOLO FOTO (sin composición textil).")

    lines.append("Devuelve el JSON conciso 100% en español.")
    return "\n".join(lines)


def _call_ollama_single_pass(
    image_list: List[str],
    user_prompt: str,
    model: str,
    ollama_url: str,
    timeout: int,
    max_retries: int,
    keep_alive: str,
    use_json_schema: bool,
    extra_messages: Optional[List[dict]] = None,
    initial_num_ctx: int = DEFAULT_NUM_CTX,
) -> VLMCombinedOutput:
    """Ejecuta una pasada estructurada contra Ollama delegando al cliente HTTP unificado."""
    base_messages: List[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": user_prompt,
            "images": image_list,
        },
    ]
    if extra_messages:
        base_messages.extend(extra_messages)

    parsed, _ = call_ollama_structured_chat(
        messages=base_messages,
        schema_model=VLMCombinedOutput,
        format_schema_model=VLMRequestSchema,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        num_ctx=initial_num_ctx,
        num_predict=DEFAULT_NUM_PREDICT,
        repeat_penalty=DEFAULT_REPEAT_PENALTY,
        keep_alive=keep_alive,
        use_json_schema=use_json_schema,
        post_fn=requests.post,
    )
    return parsed


def run_vlm_inference(
    image_base64: str,
    color_cv: ColorInfo,
    metadata: Optional[ProductInputMetadata] = None,
    calidad_cv: Optional[ImageQualityCV] = None,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    keep_alive: str = "15m",
    use_json_schema: bool = True,
    subsample_collage_base64: Optional[str] = None,
    zone_subsamples: Optional[Sequence[ZoneSubsampleInfo]] = None,
    visual_prior: Optional[VisualClassifierPrior] = None,
    fallback_model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    enable_confidence_fallback: bool = True,
    allow_same_model_fallback: bool = False,
) -> VLMInferenceResult:
    """Invoca Ollama local con orden cognitivo, índice híbrido de confianza y respaldo opcional."""
    has_collage = bool(subsample_collage_base64)
    subsamples_count = len(zone_subsamples) if zone_subsamples else 0
    pass1_images = [image_base64]

    user_prompt = _build_user_prompt(
        color_cv=color_cv,
        metadata=metadata,
        calidad_cv=calidad_cv,
        zone_subsamples=zone_subsamples,
        has_subsample_collage=False,
        visual_prior=visual_prior,
    )

    start_time = time.perf_counter()
    parsed = _call_ollama_single_pass(
        image_list=pass1_images,
        user_prompt=user_prompt,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        keep_alive=keep_alive,
        use_json_schema=use_json_schema,
    )

    initial_strategy = (
        "hibrida_fashionclip_y_vlm"
        if visual_prior is not None
        else ("estandar_cv_3_zonas" if subsamples_count == 3 else "estandar_vista_unica")
    )
    confidence = compute_extraction_confidence(
        raw_parsed=parsed,
        color_cv=color_cv,
        calidad_cv=calidad_cv,
        visual_prior=visual_prior,
        threshold=confidence_threshold,
        modelo_inicial=model,
        modelo_final=model,
        fallback_activado=False,
        estrategia_usada=initial_strategy,
        submuestreos_usados=subsamples_count,
    )

    final_parsed = parsed
    final_model = model
    final_confidence = confidence

    if enable_confidence_fallback and confidence.indice_confianza < confidence_threshold:
        candidate_fallback = (
            fallback_model.strip()
            if isinstance(fallback_model, str) and fallback_model.strip()
            else DEFAULT_FALLBACK_MODEL
        )
        use_external_model = bool(
            candidate_fallback
            and candidate_fallback.lower() != model.lower()
            and check_ollama_health(ollama_url=ollama_url, model=candidate_fallback)
        )

        if use_external_model or allow_same_model_fallback:
            feedback_lines = confidence.factores_penalizacion or [
                f"La confianza inicial fue baja ({confidence.indice_confianza:.2f} < {confidence_threshold:.2f}). "
                "Reinspecciona la prenda y evita alucinaciones o anglicismos."
            ]
            feedback_text = " | ".join(feedback_lines)
            fallback_images = [image_base64] + ([subsample_collage_base64] if subsample_collage_base64 else [])

            try:
                if use_external_model:
                    fallback_prompt = (
                        _build_user_prompt(
                            color_cv=color_cv,
                            metadata=metadata,
                            calidad_cv=calidad_cv,
                            zone_subsamples=zone_subsamples,
                            has_subsample_collage=has_collage,
                            visual_prior=visual_prior,
                        )
                        + "\n\nALERTAS DEL PRIMER MODELO A CORREGIR CON MÁXIMA PRECISIÓN:\n- "
                        + "\n- ".join(feedback_lines)
                    )
                    alt_parsed = _call_ollama_single_pass(
                        image_list=fallback_images,
                        user_prompt=fallback_prompt,
                        model=candidate_fallback,
                        ollama_url=ollama_url,
                        timeout=timeout,
                        max_retries=0,
                        keep_alive=keep_alive,
                        use_json_schema=use_json_schema,
                    )
                    alt_model = candidate_fallback
                    alt_strategy = "fallback_modelo_respaldo"
                else:
                    refined = refine_vlm_with_error_feedback(
                        image_base64=image_base64,
                        color_cv=color_cv,
                        previous_output=parsed,
                        error_feedback=feedback_text,
                        metadata=metadata,
                        calidad_cv=calidad_cv,
                        visual_prior=visual_prior,
                        model=model,
                        ollama_url=ollama_url,
                        timeout=timeout,
                        keep_alive=keep_alive,
                        use_json_schema=use_json_schema,
                        subsample_collage_base64=subsample_collage_base64,
                        zone_subsamples=zone_subsamples,
                        _return_raw=True,
                    )
                    alt_parsed = VLMCombinedOutput(
                        observacion_visual=parsed.observacion_visual,
                        catalogo=refined.catalogo,
                        metadata_enriquecida=refined.metadata_enriquecida,
                        evaluacion_foto=refined.evaluacion_foto,
                    )
                    alt_model = refined.modelo_usado
                    alt_strategy = "fallback_reanalisis_3_submuestreos"

                alt_confidence = compute_extraction_confidence(
                    raw_parsed=alt_parsed,
                    color_cv=color_cv,
                    calidad_cv=calidad_cv,
                    visual_prior=visual_prior,
                    threshold=confidence_threshold,
                    modelo_inicial=model,
                    modelo_final=alt_model,
                    fallback_activado=True,
                    estrategia_usada=alt_strategy,
                    submuestreos_usados=subsamples_count,
                )

                if alt_confidence.indice_confianza >= confidence.indice_confianza:
                    final_parsed = alt_parsed
                    final_model = alt_model
                    final_confidence = alt_confidence
                else:
                    final_confidence = confidence.model_copy(
                        update={
                            "fallback_activado": True,
                            "estrategia_usada": f"{alt_strategy}_descartado_por_menor_confianza",
                        }
                    )
            except Exception as exc:
                logger.warning("Fallback de baja confianza falló (%s); se conserva pase 1.", exc)
                final_confidence = confidence.model_copy(
                    update={
                        "fallback_activado": True,
                        "estrategia_usada": "fallback_error_conservado_pase1",
                    }
                )
        else:
            final_confidence = confidence.model_copy(
                update={
                    "fallback_activado": False,
                    "estrategia_usada": "confianza_baja_sin_modelo_respaldo",
                }
            )

    sanitized = sanitize_vlm_output(final_parsed, color_cv=color_cv, visual_prior=visual_prior)
    elapsed = round(time.perf_counter() - start_time, 2)

    return VLMInferenceResult(
        catalogo=sanitized.catalogo,
        metadata_enriquecida=sanitized.metadata_enriquecida,
        evaluacion_foto=sanitized.evaluacion_foto,
        modelo_usado=final_model,
        tiempo_inferencia_seg=elapsed,
        confianza_extraccion=final_confidence,
    )


def refine_vlm_with_error_feedback(
    image_base64: str,
    color_cv: ColorInfo,
    previous_output: VLMCombinedOutput,
    error_feedback: str,
    metadata: Optional[ProductInputMetadata] = None,
    calidad_cv: Optional[ImageQualityCV] = None,
    visual_prior: Optional[VisualClassifierPrior] = None,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    keep_alive: str = "15m",
    use_json_schema: bool = True,
    subsample_collage_base64: Optional[str] = None,
    zone_subsamples: Optional[Sequence[ZoneSubsampleInfo]] = None,
    _return_raw: bool = False,
) -> VLMInferenceResult:
    """Envía un segundo prompt multi-turno mencionando el error exacto para aumentar la precisión."""
    if not error_feedback or not error_feedback.strip():
        raise ValueError("Debes describir el error detectado para enviar el prompt de refinamiento.")

    prev_json = json.dumps(previous_output.model_dump(), ensure_ascii=False)
    has_collage = bool(subsample_collage_base64)
    image_list = [image_base64] + ([subsample_collage_base64] if subsample_collage_base64 else [])

    correction_prompt = (
        "REVISIÓN Y CORRECCIÓN:\n"
        f"- Error detectado: {error_feedback.strip()}\n"
        "Reinspecciona la foto, corrige los campos afectados en español OFFCORSS y devuelve el JSON completo."
    )

    start_time = time.perf_counter()
    parsed = _call_ollama_single_pass(
        image_list=image_list,
        user_prompt=_build_user_prompt(
            color_cv=color_cv,
            metadata=metadata,
            calidad_cv=calidad_cv,
            zone_subsamples=zone_subsamples,
            has_subsample_collage=has_collage,
            visual_prior=visual_prior,
        ),
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=0,
        keep_alive=keep_alive,
        use_json_schema=use_json_schema,
        extra_messages=[
            {"role": "assistant", "content": prev_json},
            {"role": "user", "content": correction_prompt},
        ],
        initial_num_ctx=max(DEFAULT_NUM_CTX, 6144),
    )
    final_obj = parsed if _return_raw else sanitize_vlm_output(parsed, color_cv=color_cv, visual_prior=visual_prior)
    refined_confidence = compute_extraction_confidence(
        raw_parsed=parsed,
        color_cv=color_cv,
        calidad_cv=calidad_cv,
        visual_prior=visual_prior,
        modelo_inicial=model,
        modelo_final=model,
        fallback_activado=False,
        estrategia_usada="refinamiento_guiado_usuario",
        submuestreos_usados=len(zone_subsamples) if zone_subsamples else 0,
    )
    elapsed = round(time.perf_counter() - start_time, 2)

    return VLMInferenceResult(
        catalogo=final_obj.catalogo,
        metadata_enriquecida=final_obj.metadata_enriquecida,
        evaluacion_foto=final_obj.evaluacion_foto,
        modelo_usado=model,
        tiempo_inferencia_seg=elapsed,
        confianza_extraccion=refined_confidence,
    )
