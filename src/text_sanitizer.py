"""Módulo de saneamiento 100% español, detección de alucinaciones e índice híbrido de confianza.

Desacoplado de `vlm_inference.py` para mantener responsabilidades claras (Clean Code):
- Normalización de anglicismos de moda hacia español OFFCORSS.
- Detección de bucles de repetición, contradicciones y alucinaciones de VLMs compactos.
- Anclaje estructural con FashionCLIP de alta confianza y cálculo del índice híbrido.
"""

from __future__ import annotations

import os
import re
from typing import List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    ExtractionConfidenceReport,
    ImageQualityCV,
    PhotoAssessment,
    VisualClassifierPrior,
)
from src.vision_cv import hex_to_rgb, rgb_to_spanish_color_name

DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("OFFCORSS_CONFIDENCE_THRESHOLD", "0.75"))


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


def has_repetition_loop(parsed: VLMCombinedOutput) -> Optional[str]:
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
            if len(cleaned.split()) <= 5 and len(cleaned) <= 42:
                exploded.append(cleaned)
    deduped = _dedupe_clean(exploded, lower=True)
    if len(deduped) < 4:
        for term in fallback_terms:
            t = normalize_spanish_fashion_text(term).strip().lower()
            if t and t not in deduped and len(t.split()) <= 4:
                deduped.append(t)
    return deduped[:6]


def sanitize_vlm_output(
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
    sec_colors_raw = [_normalize_color_label(c, fallback="") for c in enr.colores_secundarios]
    sec_colors = [c for c in _dedupe_clean(sec_colors_raw) if c.lower() != dom_color.lower()]
    if not sec_colors and len(color_cv.paleta) > 1:
        sec_colors = [
            s.nombre_aproximado
            for s in color_cv.paleta[1:]
            if s.nombre_aproximado.lower() != dom_color.lower()
        ]

    # 2. Vocabulario 100% español en tipo_prenda, piezas_detectadas y atributos constructivos
    tipo_prenda = normalize_spanish_fashion_text(enr.tipo_prenda)
    piezas_raw = [normalize_spanish_fashion_text(p) for p in enr.piezas_detectadas]
    piezas = [p for p in _dedupe_clean(piezas_raw) if p.lower() not in _NON_GARMENT_PIECES]
    if not piezas and tipo_prenda:
        piezas = [tipo_prenda]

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
        if linea == "Body - one piece" and visual_prior.rango_edad_sugerido == "0-24 meses" and rango_edad != "0-24 meses":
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


def detect_output_quality_issues(
    parsed: VLMCombinedOutput,
    color_cv: ColorInfo,
    calidad_cv: Optional[ImageQualityCV] = None,
    visual_prior: Optional[VisualClassifierPrior] = None,
) -> List[str]:
    """Detecta errores semánticos, anglicismos, bucles o contradicciones para el índice de confianza."""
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

    rep_issue = has_repetition_loop(parsed)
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
    issues = detect_output_quality_issues(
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
