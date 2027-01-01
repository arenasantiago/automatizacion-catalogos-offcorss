"""Módulo 3: Inferencia multimodal local con Ollama (Structured Outputs + saneamiento)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import requests
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from src.ingestion import _resize_preserving_aspect, encode_image_to_base64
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
from src.vision_cv import (
    analyze_three_zone_subsamples,
    build_three_zone_subsample_collage,
    hex_to_rgb,
    rgb_to_spanish_color_name,
    smart_crop_garment,
)

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
DEFAULT_FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", "").strip()
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("OFFCORSS_CONFIDENCE_THRESHOLD", "0.75"))
DEFAULT_TIMEOUT_SEC = 600
# Qwen2.5-VL en Ollama escala cualquier imagen a mínimo 802.816 px (1.066 tokens visuales).
# Recorte inteligente de fondo + 672 px consume los MISMOS 1.066 tokens que 280 px pero sin perder nitidez.
DEFAULT_VLM_IMAGE_MAX_SIZE = 672
DEFAULT_SUBSAMPLE_TILE_SIZE = (140, 140)
# Contexto fijo 4096 alineado en extracción y verificación (evita recargar el modelo de 3.2 GB)
# num_predict=900 es solo techo de seguridad (Ollama para al cerrar el JSON) para evitar cortes EOF
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 900
DEFAULT_REPEAT_PENALTY = 1.15
_CTX_EXCEEDED_RE = re.compile(r"request\s*\((\d+)\s*tokens\)\s*exceeds\s+the\s+available\s+context\s+size", re.IGNORECASE)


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


class VLMCombinedOutput(BaseModel):
    """Contrato combinado que Ollama devuelve en formato JSON estricto."""

    observacion_visual: str = Field(
        default="",
        description="Descripción visual literal breve generada antes de clasificar la prenda",
    )
    catalogo: CatalogCopy = Field(..., description="Texto comercial y SEO listo para e-commerce")
    metadata_enriquecida: EnrichedMetadata = Field(
        ..., description="Atributos detallados de prenda inferidos directamente desde la foto"
    )
    evaluacion_foto: PhotoAssessment = Field(
        default_factory=PhotoAssessment,
        description="Evaluación visual de la foto para publicación en catálogo digital",
    )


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
    """Imágenes preparadas para VLM: vista nítida recortada de fondo + tira de 3 submuestreos."""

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
) -> PreparedVLMImages:
    """Prepara la foto optimizada (recorte de fondo + 672px) y las métricas CV de 3 zonas.

    Siempre calcula los 3 submuestreos cromáticos deterministas (<0.1s, 0 tokens extra).
    La tira visual de 3 recortes solo se codifica cuando `include_three_zone_subsamples=True`
    (ej. para respaldo de baja confianza o refinamiento explícito), evitando lentitud en CPU.
    """
    cropped = smart_crop_garment(img)
    primary_img = _resize_preserving_aspect(cropped, max_size=max_size)
    primary_b64 = encode_image_to_base64(primary_img, quality=90)

    collage_b64: Optional[str] = None
    collage_size: Optional[Tuple[int, int]] = None

    if include_three_zone_subsamples:
        collage_img, zones_info = build_three_zone_subsample_collage(
            img=img,
            tile_size=tile_size,
        )
        collage_b64 = encode_image_to_base64(collage_img, quality=88)
        collage_size = collage_img.size
    else:
        zones_info, _ = analyze_three_zone_subsamples(img=img)

    return PreparedVLMImages(
        primary_base64=primary_b64,
        subsample_collage_base64=collage_b64,
        zones_info=zones_info,
        primary_size=primary_img.size,
        collage_size=collage_size,
    )


# Diccionario de traducción/normalización de anglicismos de moda hacia español OFFCORSS
SPANISH_GARMENT_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"\btwo[-\s]?piece\s+set\b", "conjunto de dos piezas"),
    (r"\btwo[-\s]?piece\b", "conjunto de dos piezas"),
    (r"\bwide[-\s]?leg\s+pants\b", "pantalón pierna ancha"),
    (r"\bwide[-\s]?leg\b", "pierna ancha"),
    (r"\btank\s+top\b", "blusa sin mangas"),
    (r"\bsleeveless\s+top\b", "blusa sin mangas"),
    (r"\bcrop\s+top\b", "blusa corta"),
    (r"\bpolo\s+shirt\b", "camiseta tipo polo"),
    (r"\blong[-\s]?sleeve\b", "manga larga"),
    (r"\bshort[-\s]?sleeve\b", "manga corta"),
    (r"\bsleeveless\b", "sin mangas"),
    (r"\bjumpsuits?\b", "enterizo"),
    (r"\bjump\s+suits?\b", "enterizo"),
    (r"\brompers?\b", "enterizo corto"),
    (r"\bonesies?\b", "body"),
    (r"\bbodysuits?\b", "body"),
    (r"\bt[-\s]?shirts?\b", "camiseta"),
    (r"\btees?\b", "camiseta"),
    (r"\bhoodies?\b", "buzo con capota"),
    (r"\bsweatshirts?\b", "buzo"),
    (r"\bsweaters?\b", "buzo tejido"),
    (r"\bpullovers?\b", "buzo"),
    (r"\bjackets?\b", "chaqueta"),
    (r"\bsweatpants\b", "pantalón de sudadera"),
    (r"\btrousers\b", "pantalón"),
    (r"\bpants\b", "pantalón"),
    (r"\bdresses?\b", "vestido"),
    (r"\bskirts?\b", "falda"),
    (r"\bblouses?\b", "blusa"),
    (r"\bshirts?\b", "camisa"),
    (r"\bvests?\b", "chaleco"),
    (r"\bcoats?\b", "abrigo"),
    (r"\bcardigans?\b", "cárdigan"),
    (r"\btracksuits?\b", "conjunto deportivo"),
    (r"\boutfits?\b", "conjunto"),
    (r"\bpolo\s+neck\b", "cuello polo"),
    (r"\bplaytime\b", "juego diario"),
    (r"\bbaby\s+boy\b", "bebé niño"),
    (r"\bbaby\s+girl\b", "bebé niña"),
    (r"\bcute\s+baby\s+clothes\b", "ropa infantil"),
    (r"\bfor\s+boys\b", "para niño"),
    (r"\bfor\s+girls\b", "para niña"),
    (r"\bbuttons?\b", "botones"),
    (r"\bpockets?\b", "bolsillos"),
    (r"\bruffles?\b", "boleros"),
    (r"\bpeplum\b", "bolero en cintura"),
]
_COMPILED_SPANISH_REPLACEMENTS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(pattern, flags=re.IGNORECASE), spanish)
    for pattern, spanish in SPANISH_GARMENT_REPLACEMENTS
]

_NON_GARMENT_PIECES = {
    "botones",
    "boton",
    "botón",
    "broches",
    "broche",
    "cremallera",
    "bolsillos",
    "bolsillo",
    "cuello",
    "cuello redondo",
    "cuello polo",
    "manga",
    "mangas",
    "estampado",
    "bolero",
    "boleros",
    "cintura",
    "cintura elástica",
    "puños",
    "detalle",
    "detalles",
}

_INVALID_PATTERNS = {
    "botones",
    "boton",
    "botón",
    "prenda sola",
    "fondo plano",
    "con modelo",
    "broches",
}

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


def _format_cv_palette(color_cv: ColorInfo) -> str:
    """Formatea la paleta CV como texto compacto y objetivo para el prompt del VLM."""
    if color_cv.paleta:
        parts = [
            f"{swatch.nombre_aproximado} ({swatch.porcentaje:.1f}%)"
            for swatch in color_cv.paleta
        ]
        return ", ".join(parts)
    return f"{color_cv.nombre_aproximado} ({color_cv.porcentaje_dominante:.1f}%)"


def _format_zone_subsamples(zones: Optional[Sequence[ZoneSubsampleInfo]]) -> str:
    """Formatea el resumen cromático compacto de los 3 submuestreos de zona (0 tokens visuales extra)."""
    if not zones:
        return ""
    parts = [
        f"{z.zona.capitalize()}: {z.color_dominante} ({z.porcentaje_dominante:.0f}%)"
        for z in zones
    ]
    return " | ".join(parts)


def _format_visual_prior(visual_prior: Optional[VisualClassifierPrior]) -> str:
    """Formatea de forma ultracompacta las probabilidades de FashionCLIP para anclar al VLM."""
    if visual_prior is None:
        return ""
    return (
        f"FashionCLIP: prenda={visual_prior.tipo_prenda_top} ({visual_prior.confianza_prenda:.0%}, "
        f"linea={visual_prior.linea_sugerida}), "
        f"conjunto={'Sí' if visual_prior.es_conjunto else 'No'} ({visual_prior.confianza_conjunto:.0%}), "
        f"manga={visual_prior.tipo_manga} ({visual_prior.confianza_manga:.0%}), "
        f"toma={visual_prior.tipo_toma} ({visual_prior.confianza_toma:.0%}), "
        f"edad={visual_prior.rango_edad_sugerido}."
    )


def _build_user_prompt(
    color_cv: ColorInfo,
    metadata: Optional[ProductInputMetadata] = None,
    calidad_cv: Optional[ImageQualityCV] = None,
    zone_subsamples: Optional[Sequence[ZoneSubsampleInfo]] = None,
    has_subsample_collage: bool = False,
    visual_prior: Optional[VisualClassifierPrior] = None,
) -> str:
    """Construye un prompt compacto con evidencia CV + probabilidades FashionCLIP."""
    lines = [
        f"Color CV: {color_cv.nombre_aproximado} | Paleta: {_format_cv_palette(color_cv)}.",
    ]
    if visual_prior is not None:
        lines.append(_format_visual_prior(visual_prior))
    if zone_subsamples:
        lines.append(f"Zonas CV: {_format_zone_subsamples(zone_subsamples)}.")
    if has_subsample_collage:
        lines.append("Incluye foto principal + tira de 3 zonas (Superior/Media/Inferior).")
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


def _dedupe_clean(items: List[str], lower: bool = False) -> List[str]:
    """Limpia espacios y elimina duplicados preservando orden."""
    seen: set[str] = set()
    cleaned: List[str] = []
    for raw in items:
        val = raw.strip()
        if not val:
            continue
        if lower:
            val = val.lower()
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


def _normalize_color_label(raw_color: str, fallback: str) -> str:
    """Convierte códigos HEX accidentales a nombre comercial en español."""
    text = raw_color.strip()
    if not text:
        return fallback
    rgb = hex_to_rgb(text)
    if rgb is not None:
        return rgb_to_spanish_color_name(rgb)
    return text


def _preserve_case_replace(match: re.Match[str], replacement: str) -> str:
    """Preserva capitalización inicial (o MAYÚSCULAS) al traducir un anglicismo a español."""
    token = match.group(0)
    if token.isupper() and len(token) > 1:
        return replacement.upper()
    if token[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def normalize_spanish_fashion_text(text: str) -> str:
    """Traduce anglicismos frecuentes de moda (ej. jumpsuit -> enterizo) hacia español OFFCORSS."""
    out = text.strip()
    if not out:
        return out
    for regex, spanish in _COMPILED_SPANISH_REPLACEMENTS:
        out = regex.sub(lambda m, repl=spanish: _preserve_case_replace(m, repl), out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _find_anglicisms(texts: Sequence[str]) -> List[str]:
    """Detecta anglicismos de moda en una lista de campos antes de la normalización."""
    found: List[str] = []
    seen: set[str] = set()
    for text in texts:
        if not text:
            continue
        for regex, _ in _COMPILED_SPANISH_REPLACEMENTS:
            for match in regex.finditer(text):
                term = match.group(0).strip().lower()
                if term and term not in seen:
                    seen.add(term)
                    found.append(term)
    return found


def _has_repetition_loop(parsed: VLMCombinedOutput) -> Optional[str]:
    """Detecta bucles de repetición típicos de VLMs compactos (sin penalizar botones reales de polo)."""
    enr = parsed.metadata_enriquecida
    cat = parsed.catalogo
    bucket_texts: List[str] = [
        cat.descripcion_corta,
        enr.estampado_patron,
        enr.sugerencia_combinacion,
        *cat.atributos_destacados,
        *cat.bullets,
        *enr.detalles_visibles,
    ]
    phrase_counts: dict[str, int] = {}
    for raw in bucket_texts:
        norm = re.sub(r"\s+", " ", raw.strip().lower()).rstrip(".")
        if len(norm) >= 8:
            phrase_counts[norm] = phrase_counts.get(norm, 0) + 1
    for phrase, count in phrase_counts.items():
        if count >= 3:
            return f"Frase repetida en bucle ({count} veces): '{phrase}'"

    # Detectar el bucle específico de botones inventados en parte superior/inferior o en piezas/estampado
    joined = " ".join(bucket_texts).lower()
    if "botones en la parte superior" in joined and "botones en la parte inferior" in joined:
        return "Posible alucinación repetitiva de botones en parte superior e inferior."
    return None


def _sanitize_seo_tags(raw_tags: Sequence[str], fallback_terms: Sequence[str]) -> List[str]:
    """Separa etiquetas SEO pegadas con comas, traduce anglicismos y filtra frases largas."""
    exploded: List[str] = []
    for raw in raw_tags:
        for chunk in re.split(r"[,;|]+", raw):
            cleaned = normalize_spanish_fashion_text(chunk).strip().lower()
            cleaned = re.sub(r"\s+", " ", cleaned)
            if not cleaned:
                continue
            # Evitar párrafos largos metidos en una etiqueta SEO (máximo 5 palabras)
            if len(cleaned.split()) <= 5 and len(cleaned) <= 42:
                exploded.append(cleaned)
    deduped = _dedupe_clean(exploded, lower=True)
    if len(deduped) < 4:
        for term in fallback_terms:
            t = normalize_spanish_fashion_text(term).strip().lower()
            if t and t not in deduped and len(t.split()) <= 4:
                deduped.append(t)
    return deduped[:6]


def _sanitize_vlm_output(
    parsed: VLMCombinedOutput,
    color_cv: ColorInfo,
    visual_prior: Optional[VisualClassifierPrior] = None,
) -> VLMCombinedOutput:
    """Normaliza errores típicos de VLMs compactos y ancla hechos estructurales con FashionCLIP de alta confianza."""
    enr = parsed.metadata_enriquecida
    cat = parsed.catalogo
    photo = parsed.evaluacion_foto

    # 1. Normalizar colores (evitar HEX en campos textuales y evitar duplicados)
    dom_color = _normalize_color_label(enr.color_dominante, fallback=color_cv.nombre_aproximado)
    sec_colors_raw = [
        _normalize_color_label(c, fallback="") for c in enr.colores_secundarios
    ]
    sec_colors = [
        c for c in _dedupe_clean(sec_colors_raw) if c.lower() != dom_color.lower()
    ]
    if not sec_colors and len(color_cv.paleta) > 1:
        sec_colors = [
            s.nombre_aproximado
            for s in color_cv.paleta[1:]
            if s.nombre_aproximado.lower() != dom_color.lower()
        ]

    # 2. Vocabulario 100% español en tipo_prenda, piezas_detectadas y atributos constructivos
    tipo_prenda = normalize_spanish_fashion_text(enr.tipo_prenda)
    piezas_raw = [normalize_spanish_fashion_text(p) for p in enr.piezas_detectadas]
    piezas = [
        p for p in _dedupe_clean(piezas_raw)
        if p.lower() not in _NON_GARMENT_PIECES
    ]
    if not piezas and tipo_prenda:
        piezas = [tipo_prenda]

    # Coherencia de Body: si el tipo o nombre comercial indica claramente un body (y no un conjunto),
    # corregir cuando el modelo 3B lo clasificó por error como 'Sets y conjuntos'
    linea = enr.linea
    tipo_low = tipo_prenda.lower()
    nombre_low = cat.nombre_comercial.lower()
    is_clear_body = (
        ("body" in tipo_low or "one piece" in tipo_low or nombre_low.startswith("body "))
        and "conjunto" not in tipo_low
        and "conjunto" not in nombre_low
        and "set" not in tipo_low
    )
    if is_clear_body:
        linea = "Body - one piece"
        es_conjunto = False
        piezas = [tipo_prenda if tipo_prenda else "Body"]
    else:
        es_conjunto = enr.es_conjunto or (linea == "Sets y conjuntos") or (len(piezas) >= 2)

    tipo_manga = enr.tipo_manga
    rango_edad = enr.rango_edad_sugerido
    genero = enr.genero_sugerido

    # Anclaje determinista cuando FashionCLIP tiene alta confianza matemática en hechos objetivos
    if visual_prior is not None:
        if visual_prior.confianza_prenda >= 0.72 and visual_prior.confianza_conjunto >= 0.75:
            if visual_prior.linea_sugerida == "Body - one piece" and linea != "Body - one piece":
                linea = "Body - one piece"
                es_conjunto = False
                if not tipo_prenda or "conjunto" in tipo_prenda.lower() or "enterizo" in tipo_prenda.lower():
                    tipo_prenda = visual_prior.tipo_prenda_top
                piezas = [tipo_prenda]
            elif visual_prior.es_conjunto and linea != "Sets y conjuntos":
                linea = "Sets y conjuntos"
                es_conjunto = True
                if "enterizo" in tipo_prenda.lower() or "vestido" in tipo_prenda.lower():
                    tipo_prenda = visual_prior.tipo_prenda_top
        if visual_prior.confianza_manga >= 0.78 and tipo_manga != visual_prior.tipo_manga:
            tipo_manga = visual_prior.tipo_manga
        if linea == "Body - one piece" and rango_edad != "0-24 meses":
            rango_edad = "0-24 meses"
            if genero == "Niño":
                genero = "Bebé niño"
            elif genero == "Niña":
                genero = "Bebé niña"

    detalles = _dedupe_clean([normalize_spanish_fashion_text(d) for d in enr.detalles_visibles])

    estilo = normalize_spanish_fashion_text(enr.estilo)
    if estilo.lower() in {"fondo plano", "prenda sola", "con modelo", "foto", "imagen"}:
        estilo = "Casual"

    estampado = normalize_spanish_fashion_text(enr.estampado_patron)
    if estampado.lower() in _INVALID_PATTERNS:
        estampado = "Liso"

    ocasion = normalize_spanish_fashion_text(enr.ocasion_de_uso)

    sugerencia = normalize_spanish_fashion_text(enr.sugerencia_combinacion)
    if len(sugerencia) < 6 or "botones en la parte" in sugerencia.lower():
        sugerencia = f"Combina con calzado casual neutro que contraste con {dom_color.lower()}."

    sanitized_enr = enr.model_copy(
        update={
            "tipo_prenda": tipo_prenda,
            "linea": linea,
            "tipo_manga": tipo_manga,
            "rango_edad_sugerido": rango_edad,
            "genero_sugerido": genero,
            "color_dominante": dom_color,
            "colores_secundarios": sec_colors,
            "piezas_detectadas": piezas,
            "es_conjunto": es_conjunto,
            "detalles_visibles": detalles,
            "estilo": estilo,
            "ocasion_de_uso": ocasion,
            "estampado_patron": estampado,
            "sugerencia_combinacion": sugerencia,
        }
    )

    # 3. Título comercial real en español (evitar que el VLM devuelva solo "OFFCORSS")
    nombre = normalize_spanish_fashion_text(cat.nombre_comercial)
    if len(nombre) < 4 or nombre.lower() in {"offcorss", "prenda", "ropa", "producto"}:
        parts = [sanitized_enr.tipo_prenda.strip(), dom_color]
        if sanitized_enr.genero_sugerido != "Unisex":
            parts.append(sanitized_enr.genero_sugerido)
        nombre = " ".join(p for p in parts if p)

    descripcion = normalize_spanish_fashion_text(cat.descripcion_corta)
    atributos = _dedupe_clean([normalize_spanish_fashion_text(a) for a in cat.atributos_destacados])
    bullets = _dedupe_clean([normalize_spanish_fashion_text(b) for b in cat.bullets])
    seo_tags = _sanitize_seo_tags(
        cat.palabras_clave_seo,
        fallback_terms=[
            sanitized_enr.tipo_prenda,
            sanitized_enr.linea,
            dom_color,
            sanitized_enr.genero_sugerido,
            sanitized_enr.estilo,
            sanitized_enr.ocasion_de_uso,
        ],
    )

    sanitized_cat = cat.model_copy(
        update={
            "nombre_comercial": nombre,
            "descripcion_corta": descripcion,
            "atributos_destacados": atributos,
            "bullets": bullets,
            "palabras_clave_seo": seo_tags,
        }
    )

    tipo_toma = photo.tipo_toma
    if visual_prior is not None and visual_prior.confianza_toma >= 0.80:
        tipo_toma = visual_prior.tipo_toma

    sanitized_photo = photo.model_copy(
        update={
            "tipo_toma": tipo_toma,
            "observaciones": _dedupe_clean(photo.observaciones),
        }
    )

    return VLMCombinedOutput(
        observacion_visual=parsed.observacion_visual.strip(),
        catalogo=sanitized_cat,
        metadata_enriquecida=sanitized_enr,
        evaluacion_foto=sanitized_photo,
    )


def _detect_output_quality_issues(
    parsed: VLMCombinedOutput,
    color_cv: ColorInfo,
    calidad_cv: Optional[ImageQualityCV] = None,
    visual_prior: Optional[VisualClassifierPrior] = None,
) -> List[str]:
    """Detecta errores semánticos, anglicismos, bucles o contradicciones para guiar el índice de confianza y el fallback."""
    issues: List[str] = []
    cat = parsed.catalogo
    enr = parsed.metadata_enriquecida

    nombre = cat.nombre_comercial.strip()
    if len(nombre) < 8 or nombre.lower() in {"offcorss", "prenda", "producto", "ropa"}:
        issues.append(
            f"`catalogo.nombre_comercial` ('{nombre}') es demasiado genérico; debe describir la prenda real."
        )

    anglicisms = _find_anglicisms(
        [
            enr.tipo_prenda,
            *enr.piezas_detectadas,
            cat.nombre_comercial,
            cat.descripcion_corta,
        ]
    )
    if anglicisms:
        issues.append(
            f"Se detectaron anglicismos ({', '.join(anglicisms)}); `tipo_prenda` y textos deben estar 100% en español OFFCORSS."
        )

    invalid_pieces = [p for p in enr.piezas_detectadas if p.strip().lower() in _NON_GARMENT_PIECES]
    if invalid_pieces:
        issues.append(
            f"`piezas_detectadas` incluye elementos que no son prendas ({invalid_pieces}); lista solo prendas reales visibles."
        )

    if enr.estampado_patron.strip().lower() in _INVALID_PATTERNS:
        issues.append(
            f"`estampado_patron` dice '{enr.estampado_patron}', lo cual no es un estampado válido (usa 'liso', 'rayas', 'estampado tipográfico', etc.)."
        )

    rep_issue = _has_repetition_loop(parsed)
    if rep_issue:
        issues.append(rep_issue)

    tipo_low = enr.tipo_prenda.lower()
    if ("body" in tipo_low or "one piece" in tipo_low) and enr.linea in {"Ropa interior", "Superiores"}:
        issues.append(
            f"La prenda es un '{enr.tipo_prenda}', por lo que `linea` debe ser 'Body - one piece' y no '{enr.linea}'."
        )

    valid_pieces_count = len(
        [p for p in enr.piezas_detectadas if p.strip().lower() not in _NON_GARMENT_PIECES]
    )
    if (enr.es_conjunto or valid_pieces_count >= 2) and enr.linea != "Sets y conjuntos":
        issues.append(
            f"Detectaste un conjunto de múltiples piezas ({enr.piezas_detectadas}), "
            f"pero pusiste `linea='{enr.linea}'` en lugar de 'Sets y conjuntos'."
        )

    if hex_to_rgb(enr.color_dominante) is not None:
        issues.append(
            f"`color_dominante` contiene un código HEX ('{enr.color_dominante}') en lugar del nombre del color en español (ej. '{color_cv.nombre_aproximado}')."
        )

    bad_styles = {"fondo plano", "prenda sola", "con modelo", "foto", "imagen"}
    if enr.estilo.strip().lower() in bad_styles:
        issues.append(
            f"`estilo` dice '{enr.estilo}' (que describe la foto y no la moda); usa un estilo de moda real (ej. Casual, Clásico, Urbano, Deportivo)."
        )

    if enr.silueta_fit.strip().lower() in {"fit", "silueta", "no aplica"} and enr.linea != "Accesorios":
        issues.append(
            f"`silueta_fit` ('{enr.silueta_fit}') es ambiguo; indica un calce concreto (ej. regular, holgado, ajustado, pierna ancha)."
        )

    is_bebe_gender = enr.genero_sugerido in {"Bebé niño", "Bebé niña"}
    is_kid_gender = enr.genero_sugerido in {"Niño", "Niña"}
    if is_bebe_gender and enr.rango_edad_sugerido in {"2-7 años", "8-14 años"}:
        issues.append(
            f"Contradicción entre `genero_sugerido='{enr.genero_sugerido}'` y `rango_edad_sugerido='{enr.rango_edad_sugerido}': "
            "si es de 2-7 u 8-14 años debe ser 'Niño'/'Niña', o si es de bebé debe ser '0-24 meses'."
        )
    elif is_kid_gender and enr.rango_edad_sugerido == "0-24 meses":
        issues.append(
            f"Contradicción entre `genero_sugerido='{enr.genero_sugerido}'` y `rango_edad_sugerido='0-24 meses'`: "
            "para 0-24 meses usa 'Bebé niño' o 'Bebé niña', o ajusta el rango de edad si es talla infantil."
        )

    cv_color = color_cv.nombre_aproximado.strip().lower()
    if color_cv.porcentaje_dominante >= 55.0 and cv_color:
        declared_colors = " ".join([enr.color_dominante] + list(enr.colores_secundarios)).lower()
        cv_root = cv_color.split()[0]
        if cv_root and cv_root not in declared_colors:
            issues.append(
                f"El color principal medido por visión computacional es '{color_cv.nombre_aproximado}' "
                f"({color_cv.porcentaje_dominante:.0f}%), pero no coincide con `color_dominante='{enr.color_dominante}'`."
            )

    if calidad_cv is not None:
        if calidad_cv.nivel_calidad == "ALTA" and parsed.evaluacion_foto.calidad_ecommerce == "BAJA":
            issues.append(
                f"Contradicción en evaluación de foto: CV reporta calidad ALTA ({calidad_cv.resolucion}, fondo limpio), "
                "pero el VLM marcó `calidad_ecommerce='BAJA'`."
            )

    if visual_prior is not None:
        if visual_prior.confianza_conjunto >= 0.78 and enr.es_conjunto != visual_prior.es_conjunto:
            issues.append(
                f"Contradicción con FashionCLIP ({visual_prior.confianza_conjunto:.0%}): "
                f"CLIP indica es_conjunto={visual_prior.es_conjunto} ({visual_prior.tipo_prenda_top}), "
                f"pero el VLM respondió es_conjunto={enr.es_conjunto}."
            )
        if visual_prior.confianza_manga >= 0.78 and enr.tipo_manga != visual_prior.tipo_manga:
            issues.append(
                f"Contradicción con FashionCLIP ({visual_prior.confianza_manga:.0%}): "
                f"CLIP detectó '{visual_prior.tipo_manga}', pero el VLM puso '{enr.tipo_manga}'."
            )
        if visual_prior.confianza_toma >= 0.80 and parsed.evaluacion_foto.tipo_toma != visual_prior.tipo_toma:
            issues.append(
                f"Contradicción en tipo_toma con FashionCLIP ({visual_prior.confianza_toma:.0%}): "
                f"CLIP detectó '{visual_prior.tipo_toma}', pero el VLM puso '{parsed.evaluacion_foto.tipo_toma}'."
            )

    return issues


def compute_extraction_confidence(
    raw_parsed: VLMCombinedOutput,
    color_cv: ColorInfo,
    calidad_cv: Optional[ImageQualityCV] = None,
    visual_prior: Optional[VisualClassifierPrior] = None,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    modelo_inicial: str = "",
    modelo_final: str = "",
    fallback_activado: bool = False,
    estrategia_usada: str = "estandar_3_submuestreos",
    submuestreos_usados: int = 3,
) -> ExtractionConfidenceReport:
    """Calcula un índice híbrido de confianza (VLM + FashionCLIP real + reglas deterministas)."""
    issues = _detect_output_quality_issues(
        raw_parsed,
        color_cv=color_cv,
        calidad_cv=calidad_cv,
        visual_prior=visual_prior,
    )
    confianza_vlm = float(max(0.0, min(1.0, raw_parsed.metadata_enriquecida.confianza_modelo)))

    penalty = 0.0
    for issue in issues:
        low = issue.lower()
        if "bucle" in low or "repetitiva" in low:
            penalty += 0.25
        elif "piezas_detectadas" in low or "no son prendas" in low:
            penalty += 0.20
        elif "anglicismo" in low:
            penalty += 0.18
        elif "contradicción" in low or "color principal medido" in low:
            penalty += 0.16
        else:
            penalty += 0.12

    confianza_reglas = round(max(0.0, min(1.0, 1.0 - penalty)), 3)
    confianza_clip: Optional[float] = None
    if visual_prior is not None:
        confianza_clip = round(float(max(0.0, min(1.0, visual_prior.confianza_global))), 3)
        indice_confianza = round(
            max(0.0, min(1.0, 0.25 * confianza_vlm + 0.35 * confianza_clip + 0.40 * confianza_reglas)),
            3,
        )
    else:
        indice_confianza = round(max(0.0, min(1.0, 0.35 * confianza_vlm + 0.65 * confianza_reglas)), 3)

    if indice_confianza >= 0.80:
        nivel = "ALTA"
    elif indice_confianza >= 0.60:
        nivel = "MEDIA"
    else:
        nivel = "BAJA"

    return ExtractionConfidenceReport(
        indice_confianza=indice_confianza,
        confianza_vlm=round(confianza_vlm, 3),
        confianza_visual_clip=confianza_clip,
        confianza_reglas=confianza_reglas,
        umbral_fallback=round(threshold, 3),
        nivel_confianza=nivel,  # type: ignore[arg-type]
        fallback_activado=fallback_activado,
        modelo_inicial=modelo_inicial,
        modelo_final=modelo_final or modelo_inicial,
        estrategia_usada=estrategia_usada,
        submuestreos_usados=submuestreos_usados,
        factores_penalizacion=issues,
    )


def _compute_needed_num_ctx(error_text: str, current_ctx: int, num_predict: int) -> Optional[int]:
    """Si Ollama reporta que el request excede num_ctx, calcula un nuevo contexto suficiente."""
    match = _CTX_EXCEEDED_RE.search(error_text)
    if not match:
        return None
    req_tokens = int(match.group(1))
    needed = req_tokens + num_predict + 512
    rounded = ((needed + 511) // 512) * 512
    capped = min(16384, max(current_ctx + 1024, rounded))
    return capped if capped > current_ctx else None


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
    """Ejecuta una pasada estructurada contra Ollama (/api/chat) con repeat_penalty y reintentos."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    active_format: object = VLMRequestSchema.model_json_schema() if use_json_schema else "json"
    active_num_ctx = initial_num_ctx
    active_num_predict = DEFAULT_NUM_PREDICT

    def _make_payload(fmt: object, messages: List[dict], num_ctx: int, num_predict: int) -> dict:
        return {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "format": fmt,
            "options": {
                "temperature": 0.05,
                "top_p": 0.85,
                "top_k": 20,
                "repeat_penalty": DEFAULT_REPEAT_PENALTY,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
            "messages": messages,
        }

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

    last_error: Optional[Exception] = None
    last_raw_content = ""

    for attempt in range(1, max_retries + 2):
        try:
            call_messages = list(base_messages)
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

            response = requests.post(
                endpoint,
                json=_make_payload(active_format, call_messages, active_num_ctx, active_num_predict),
                timeout=timeout,
            )
            if response.status_code == 400:
                needed_ctx = _compute_needed_num_ctx(
                    response.text, active_num_ctx, active_num_predict
                )
                if needed_ctx is not None:
                    active_num_ctx = needed_ctx
                    response = requests.post(
                        endpoint,
                        json=_make_payload(active_format, call_messages, active_num_ctx, active_num_predict),
                        timeout=timeout,
                    )
            if response.status_code == 400 and active_format != "json":
                err_lower = response.text.lower()
                if "format" in err_lower or "schema" in err_lower or "json" in err_lower:
                    active_format = "json"
                    response = requests.post(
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

            cleaned = _extract_json_text(raw_content)
            return VLMCombinedOutput.model_validate_json(cleaned)
        except (requests.RequestException, json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if "EOF while parsing" in str(exc):
                active_num_predict = min(2048, active_num_predict + 450)
            if attempt <= max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Falló la inferencia local con Ollama ({model}) tras {max_retries + 1} intentos: {last_error}"
    ) from last_error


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
    """Invoca Ollama local rápido (vista nítida + CV 3 zonas + FashionCLIP) y enruta a respaldo si conviene."""
    has_collage = bool(subsample_collage_base64)
    pass1_images = [image_base64]
    subsamples_count = len(zone_subsamples) if zone_subsamples else (3 if has_collage else 1)

    base_user_prompt = _build_user_prompt(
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
        user_prompt=base_user_prompt,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        keep_alive=keep_alive,
        use_json_schema=use_json_schema,
    )

    if visual_prior is not None:
        base_strategy = "hibrida_fashionclip_y_vlm"
    elif zone_subsamples:
        base_strategy = "rapida_recorte_cv_3_zonas"
    else:
        base_strategy = "rapida_vista_unica"
    confidence = compute_extraction_confidence(
        raw_parsed=parsed,
        color_cv=color_cv,
        calidad_cv=calidad_cv,
        visual_prior=visual_prior,
        threshold=confidence_threshold,
        modelo_inicial=model,
        modelo_final=model,
        fallback_activado=False,
        estrategia_usada=base_strategy,
        submuestreos_usados=subsamples_count,
    )

    final_parsed = parsed
    final_model = model
    final_confidence = confidence

    should_fallback = enable_confidence_fallback and confidence.indice_confianza < confidence_threshold

    if should_fallback:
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

        # Solo ejecutar 2.º pase si hay un modelo de respaldo real instalado o si se habilitó reintento mismo modelo.
        # En CPU local con un solo modelo 3B evita duplicar el tiempo de espera (>15 min).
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
            except Exception:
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

    sanitized = _sanitize_vlm_output(final_parsed, color_cv=color_cv, visual_prior=visual_prior)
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
    final_obj = parsed if _return_raw else _sanitize_vlm_output(parsed, color_cv=color_cv)
    elapsed = round(time.perf_counter() - start_time, 2)

    return VLMInferenceResult(
        catalogo=final_obj.catalogo,
        metadata_enriquecida=final_obj.metadata_enriquecida,
        evaluacion_foto=final_obj.evaluacion_foto,
        modelo_usado=model,
        tiempo_inferencia_seg=elapsed,
    )


if __name__ == "__main__":
    import argparse
    from src.ingestion import build_sku_from_filename, discover_images, ingest_image
    from src.vision_cv import analyze_color_clusters, analyze_image_quality

    parser = argparse.ArgumentParser(
        description="Inferencia multimodal local con Ollama (modo foto directa, sin metadata)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input"),
        help="Ruta a una imagen o carpeta de imágenes (default: data/input)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Modelo de Ollama a usar (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL,
        help="Modelo de respaldo opcional si el índice de confianza queda bajo el umbral",
    )
    args = parser.parse_args()

    if not check_ollama_health(model=args.model):
        raise SystemExit(
            f"Ollama no responde en {DEFAULT_OLLAMA_URL} o falta el modelo '{args.model}'. "
            f"Verifica con: ollama list"
        )

    images = discover_images(args.input)
    for img_path in images:
        sku = build_sku_from_filename(img_path)
        print(f"=== Procesando {sku} ({img_path.name}) [SOLO FOTO + 3 SUBMUESTREOS] ===")
        ingested_cv = ingest_image(img_path)
        analysis = analyze_color_clusters(ingested_cv.image)
        quality = analyze_image_quality(
            ingested_cv.image,
            original_size=ingested_cv.original_size,
            analysis=analysis,
        )
        bundle = prepare_vlm_image_bundle(
            ingested_cv.image,
            max_size=DEFAULT_VLM_IMAGE_MAX_SIZE,
            include_three_zone_subsamples=True,
        )
        result = run_vlm_inference(
            image_base64=bundle.primary_base64,
            color_cv=analysis.color_info,
            metadata=None,
            calidad_cv=quality,
            model=args.model,
            subsample_collage_base64=bundle.subsample_collage_base64,
            zone_subsamples=bundle.zones_info,
            fallback_model=args.fallback_model or None,
        )
        conf_txt = (
            f"{result.confianza_extraccion.indice_confianza:.2f} ({result.confianza_extraccion.nivel_confianza})"
            if result.confianza_extraccion
            else "N/A"
        )
        print(f"Modelo: {result.modelo_usado} | Confianza: {conf_txt} | Tiempo: {result.tiempo_inferencia_seg}s")
        print(
            json.dumps(
                {
                    "catalogo": result.catalogo.model_dump(),
                    "metadata_enriquecida": result.metadata_enriquecida.model_dump(),
                    "evaluacion_foto": result.evaluacion_foto.model_dump(),
                    "confianza_extraccion": (
                        result.confianza_extraccion.model_dump()
                        if result.confianza_extraccion
                        else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print()
