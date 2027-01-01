"""Módulo 4: Validador opcional de inconsistencias entre metadata ERP y visión (CV + VLM)."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Set

from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    InconsistencyItem,
    ProductInputMetadata,
    ValidationResult,
)

# Familias cromáticas comerciales para normalizar variantes de tono (ej. "azul marino" -> "azul")
COLOR_FAMILIES: Dict[str, Set[str]] = {
    "azul": {"azul", "marino", "celeste", "turquesa", "denim", "indigo", "rey", "aguamarina", "navy"},
    "rojo": {"rojo", "roja", "vinotinto", "vino", "carmesi", "escarlata", "coral", "terracota", "burdeos"},
    "rosado": {"rosado", "rosada", "rosa", "fucsia", "magenta", "salmon", "palo de rosa"},
    "blanco": {"blanco", "blanca", "hueso", "marfil", "crudo", "crema", "off white", "off-white"},
    "negro": {"negro", "negra", "azabache", "carbon"},
    "gris": {"gris", "plomo", "plateado", "ceniza", "jaspe", "melange"},
    "verde": {"verde", "oliva", "menta", "esmeralda", "militar", "bosque", "jade", "lima"},
    "amarillo": {"amarillo", "amarilla", "mostaza", "dorado", "ocre", "limon"},
    "naranja": {"naranja", "anaranjado", "mandarina", "durazno"},
    "beige": {"beige", "arena", "khaki", "caqui", "camel", "taupe", "nude"},
    "cafe": {"cafe", "marron", "chocolate", "castano", "tierra"},
    "morado": {"morado", "morada", "lila", "violeta", "purpura", "lavanda", "uva"},
}

# Grupos de líneas de catálogo compatibles entre sí (jerarquía padre/hijo o equivalentes)
COMPATIBLE_LINE_GROUPS: List[Set[str]] = [
    {"Camisetas", "Camisas", "Superiores"},
    {"Jeans y pantalones", "Pantalón de sudadera", "Leggins y pantalón de sudadera", "Inferiores"},
    {"Bermudas y pantalonetas", "Faldas y shorts", "Inferiores"},
    {"Trajes de baño", "Vestidos de baño"},
    {"Escolar", "Uniformes"},
]

# Familias canónicas de tipo de prenda para detectar contradicciones claras
GARMENT_FAMILIES: Dict[str, Set[str]] = {
    "body": {"body", "one piece", "mameluco", "pañalero", "panalero"},
    "enterizo": {"enterizo", "jumpsuit", "overall", "overol", "jardinera", "romper"},
    "vestido": {"vestido", "vestidos"},
    "conjunto": {"conjunto", "set", "sets", "dos piezas", "2 piezas", "traje", "juego"},
    "camiseta": {"camiseta", "polo", "camisa", "blusa", "top", "esqueleto", "t-shirt", "crop top"},
    "buzo": {"buzo", "saco", "chaqueta", "sudadera", "hoodie", "abrigo", "cardigan", "sueter"},
    "pantalon": {"pantalon", "pantalones", "jean", "jeans", "jogger", "leggins", "legging", "joggers"},
    "short": {"short", "shorts", "bermuda", "bermudas", "pantaloneta"},
    "falda": {"falda", "faldas", "minifalda"},
    "pijama": {"pijama", "pijamas"},
    "zapato": {"zapato", "zapatos", "tenis", "sandalia", "bota"},
}

UPPER_GARMENT_FAMILIES: Set[str] = {"camiseta", "buzo"}
LOWER_GARMENT_FAMILIES: Set[str] = {"pantalon", "short", "falda"}
GENERIC_UMBRELLA_LINES: Set[str] = {"Superiores", "Inferiores"}

MALE_GENEROS: Set[str] = {"Bebé niño", "Niño"}
FEMALE_GENEROS: Set[str] = {"Bebé niña", "Niña"}

# Patrones de tipo de manga ordenados de más específico a general
SLEEVE_PATTERNS: List[tuple[str, str]] = [
    ("sin mangas", r"\b(sin\s+mangas?|sisas?|tirantes?|tiras|esqueleto|tank\s*top)\b"),
    ("manga larga", r"\b(manga\s+larga|mangas\s+largas)\b"),
    ("manga corta", r"\b(manga\s+corta|mangas\s+cortas)\b"),
    ("manga tres cuartos", r"\b(manga\s+(3/4|tres\s+cuartos))\b"),
]

SEVERITY_ORDER = {"BAJA": 1, "MEDIA": 2, "ALTA": 3}


def _normalize_text(text: str) -> str:
    """Convierte a minúsculas, elimina tildes y normaliza espacios."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", without_accents).strip()


def _extract_color_families(text: Optional[str]) -> Set[str]:
    """Extrae las familias cromáticas presentes en un texto de color."""
    if not text:
        return set()
    norm = _normalize_text(text)
    found: Set[str] = set()
    for family, keywords in COLOR_FAMILIES.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", norm):
                found.add(family)
                break
    return found


def _extract_garment_families(text: Optional[str]) -> Set[str]:
    """Extrae categorías canónicas de prenda presentes en una descripción o tipo."""
    if not text:
        return set()
    norm = _normalize_text(text)
    found: Set[str] = set()
    for family, keywords in GARMENT_FAMILIES.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", norm):
                found.add(family)
                break
    return found


def _extract_sleeve_type(text: Optional[str]) -> Optional[str]:
    """Detecta mención explícita de tipo de manga en un texto."""
    if not text:
        return None
    norm = _normalize_text(text)
    for label, pattern in SLEEVE_PATTERNS:
        if re.search(pattern, norm):
            return label
    return None


def _are_lines_compatible(linea_base: str, linea_detectada: str) -> bool:
    """Indica si dos líneas distintas pertenecen al mismo grupo jerárquico."""
    if linea_base == linea_detectada:
        return True
    return any(
        linea_base in group and linea_detectada in group
        for group in COMPATIBLE_LINE_GROUPS
    )


def _classify_season(text: Optional[str]) -> Optional[str]:
    """Clasifica una temporada en 'calido', 'frio' o 'neutro' (todo el año / templado)."""
    if not text:
        return None
    norm = _normalize_text(text)
    neutral_terms = ("todo el ano", "toda temporada", "templado", "entretiempo", "versatil", "cualquier")
    if any(term in norm for term in neutral_terms):
        return "neutro"

    is_warm = any(term in norm for term in ("verano", "calido", "calor", "playa", "primavera"))
    is_cold = any(term in norm for term in ("invierno", "frio", "lluvia", "otono", "clima frio"))
    if is_warm and not is_cold:
        return "calido"
    if is_cold and not is_warm:
        return "frio"
    return "neutro"


def _check_color(
    metadata: ProductInputMetadata,
    color_cv: ColorInfo,
    enriched: EnrichedMetadata,
) -> Optional[InconsistencyItem]:
    """Contrasta el color registrado en metadata contra CV (paleta determinista) y VLM."""
    if not metadata.color_base:
        return None

    meta_families = _extract_color_families(metadata.color_base)
    if not meta_families:
        return None

    cv_dom_families = _extract_color_families(color_cv.nombre_aproximado)
    cv_all_families = set(cv_dom_families)
    for swatch in color_cv.paleta:
        cv_all_families |= _extract_color_families(swatch.nombre_aproximado)

    vlm_dom_families = _extract_color_families(enriched.color_dominante)
    vlm_all_families = set(vlm_dom_families)
    for sec in enriched.colores_secundarios:
        vlm_all_families |= _extract_color_families(sec)

    cv_matches = bool(cv_dom_families & meta_families)
    vlm_dom_matches = bool(vlm_dom_families & meta_families)
    cv_strong_conflict = (
        color_cv.porcentaje_dominante >= 55.0
        and bool(cv_dom_families)
        and not bool(cv_all_families & meta_families)
    )
    any_palette_matches = bool((cv_all_families | vlm_all_families) & meta_families)

    if cv_matches or (vlm_dom_matches and not cv_strong_conflict):
        return None

    severidad = "ALTA" if (not any_palette_matches and not vlm_dom_matches) else "MEDIA"
    return InconsistencyItem(
        campo="color",
        valor_metadata=metadata.color_base,
        valor_detectado=f"CV: {color_cv.nombre_aproximado} ({color_cv.hex}) | VLM: {enriched.color_dominante}",
        severidad=severidad,
        motivo=(
            "Discrepancia cromática: el color dominante detectado en la imagen "
            f"({color_cv.nombre_aproximado} / {enriched.color_dominante}) no coincide "
            f"con '{metadata.color_base}' en la metadata base."
        ),
    )


def _check_linea(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
) -> Optional[InconsistencyItem]:
    """Contrasta la línea/categoría de catálogo base contra la sugerida por el VLM."""
    if not metadata.linea_base or metadata.linea_base == enriched.linea:
        return None

    if _are_lines_compatible(metadata.linea_base, enriched.linea):
        return InconsistencyItem(
            campo="linea",
            valor_metadata=metadata.linea_base,
            valor_detectado=enriched.linea,
            severidad="BAJA",
            motivo=(
                f"Diferencia menor de categorización entre líneas compatibles "
                f"('{metadata.linea_base}' vs '{enriched.linea}')."
            ),
        )

    if enriched.linea in GENERIC_UMBRELLA_LINES and metadata.tipo_prenda_base:
        meta_families = _extract_garment_families(metadata.tipo_prenda_base)
        vlm_families = _extract_garment_families(enriched.tipo_prenda)
        if meta_families and vlm_families and (meta_families & vlm_families):
            return InconsistencyItem(
                campo="linea",
                valor_metadata=metadata.linea_base,
                valor_detectado=enriched.linea,
                severidad="BAJA",
                motivo=(
                    f"El VLM clasificó en la línea genérica '{enriched.linea}', pero confirmó "
                    f"el tipo de prenda '{enriched.tipo_prenda}' compatible con '{metadata.linea_base}'."
                ),
            )

    return InconsistencyItem(
        campo="linea",
        valor_metadata=metadata.linea_base,
        valor_detectado=enriched.linea,
        severidad="ALTA",
        motivo=(
            f"La línea registrada en ERP ('{metadata.linea_base}') contradice la categoría "
            f"visual detectada ('{enriched.linea}')."
        ),
    )


def _check_es_conjunto(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
    catalog: Optional[CatalogCopy] = None,
) -> Optional[InconsistencyItem]:
    """Verifica si la prenda fue marcada como individual siendo un conjunto (o viceversa)."""
    if metadata.es_conjunto is None:
        return None

    # Solo evaluar metadata estructural (no bullets/copy comercial, para evitar falsos positivos
    # cuando la descripción sugiere "combinar con pantalón" en una camiseta individual)
    evidence_parts = [enriched.tipo_prenda, *enriched.piezas_detectadas]
    combined_families = _extract_garment_families(" ".join(evidence_parts))

    has_upper_and_lower = bool(combined_families & UPPER_GARMENT_FAMILIES) and bool(
        combined_families & LOWER_GARMENT_FAMILIES
    )
    detected_is_set = (
        enriched.es_conjunto
        or (len(enriched.piezas_detectadas) >= 2)
        or (enriched.linea == "Sets y conjuntos")
        or ("conjunto" in combined_families)
        or has_upper_and_lower
    )

    if metadata.es_conjunto == detected_is_set:
        return None

    return InconsistencyItem(
        campo="es_conjunto",
        valor_metadata="Sí (conjunto)" if metadata.es_conjunto else "No (prenda individual)",
        valor_detectado=(
            f"{'Sí (conjunto)' if detected_is_set else 'No (prenda individual)'} "
            f"— {enriched.tipo_prenda} ({enriched.linea})"
        ),
        severidad="ALTA",
        motivo=(
            "Inconsistencia de estructura de producto: la metadata indica "
            f"{'conjunto' if metadata.es_conjunto else 'prenda individual'}, "
            f"pero la imagen muestra {'un conjunto de 2 o más piezas' if detected_is_set else 'una prenda individual'}."
        ),
    )


def _check_tipo_prenda(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
) -> Optional[InconsistencyItem]:
    """Contrasta la familia del tipo de prenda base contra lo detectado por el VLM."""
    if not metadata.tipo_prenda_base:
        return None

    meta_families = _extract_garment_families(metadata.tipo_prenda_base)
    vlm_families = _extract_garment_families(
        " ".join([enriched.tipo_prenda, *enriched.piezas_detectadas])
    )
    if enriched.linea == "Sets y conjuntos" or enriched.es_conjunto:
        vlm_families.add("conjunto")
    elif enriched.linea == "Body - one piece":
        vlm_families.add("body")
    elif enriched.linea == "Vestidos":
        vlm_families.add("vestido")

    if not meta_families or not vlm_families:
        return None

    if meta_families & vlm_families:
        return None

    return InconsistencyItem(
        campo="tipo_prenda",
        valor_metadata=metadata.tipo_prenda_base,
        valor_detectado=enriched.tipo_prenda,
        severidad="ALTA",
        motivo=(
            f"El tipo de prenda en metadata ('{metadata.tipo_prenda_base}') no corresponde "
            f"con la prenda identificada en la imagen ('{enriched.tipo_prenda}')."
        ),
    )


def _check_tipo_manga(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
    catalog: Optional[CatalogCopy] = None,
) -> Optional[InconsistencyItem]:
    """Contrasta el tipo de manga registrado contra el campo estructurado y textos del VLM."""
    if not metadata.tipo_manga_base:
        return None

    expected_sleeve = _extract_sleeve_type(metadata.tipo_manga_base)
    if not expected_sleeve:
        return None

    detected_sleeve: Optional[str] = None
    if enriched.tipo_manga and enriched.tipo_manga != "no aplica":
        detected_sleeve = enriched.tipo_manga
    else:
        candidate_texts: List[str] = [enriched.tipo_prenda, *enriched.piezas_detectadas]
        if catalog is not None:
            candidate_texts.extend(
                [
                    catalog.nombre_comercial,
                    catalog.descripcion_corta,
                    *catalog.atributos_destacados,
                    *catalog.bullets,
                ]
            )
        detected_sleeve = _extract_sleeve_type(" ".join(candidate_texts))

    if not detected_sleeve or detected_sleeve == expected_sleeve:
        return None

    return InconsistencyItem(
        campo="tipo_manga",
        valor_metadata=metadata.tipo_manga_base,
        valor_detectado=detected_sleeve,
        severidad="MEDIA",
        motivo=(
            f"La metadata indica '{metadata.tipo_manga_base}', pero la detección visual "
            f"identifica '{detected_sleeve}'."
        ),
    )


def _check_genero(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
) -> Optional[InconsistencyItem]:
    """Detecta contradicciones claras de género (niño vs niña) ignorando Unisex."""
    if not metadata.genero_base or not enriched.genero_sugerido:
        return None
    if "Unisex" in (metadata.genero_base, enriched.genero_sugerido):
        return None

    meta_is_male = metadata.genero_base in MALE_GENEROS
    meta_is_female = metadata.genero_base in FEMALE_GENEROS
    vlm_is_male = enriched.genero_sugerido in MALE_GENEROS
    vlm_is_female = enriched.genero_sugerido in FEMALE_GENEROS

    if (meta_is_male and vlm_is_female) or (meta_is_female and vlm_is_male):
        return InconsistencyItem(
            campo="genero",
            valor_metadata=metadata.genero_base,
            valor_detectado=enriched.genero_sugerido,
            severidad="MEDIA",
            motivo=(
                f"El género en metadata ('{metadata.genero_base}') difiere del segmento "
                f"sugerido visualmente ('{enriched.genero_sugerido}')."
            ),
        )
    return None


def _check_temporada(
    metadata: ProductInputMetadata,
    enriched: EnrichedMetadata,
) -> Optional[InconsistencyItem]:
    """Detecta contradicciones directas de clima/temporada (cálido vs frío)."""
    if not metadata.temporada_base or not enriched.temporada:
        return None

    meta_season = _classify_season(metadata.temporada_base)
    vlm_season = _classify_season(enriched.temporada)
    if not meta_season or not vlm_season or "neutro" in (meta_season, vlm_season):
        return None

    if meta_season == vlm_season:
        return None

    return InconsistencyItem(
        campo="temporada",
        valor_metadata=metadata.temporada_base,
        valor_detectado=enriched.temporada,
        severidad="BAJA",
        motivo=(
            f"Posible desajuste de temporada entre metadata ('{metadata.temporada_base}') "
            f"y sugerencia visual ('{enriched.temporada}')."
        ),
    )


def validate_product(
    metadata: Optional[ProductInputMetadata],
    color_cv: ColorInfo,
    enriched: EnrichedMetadata,
    catalog: Optional[CatalogCopy] = None,
) -> ValidationResult:
    """Ejecuta validación ERP si existe metadata base; en modo solo foto devuelve SIN_METADATA."""
    if metadata is None or not metadata.has_erp_metadata():
        return ValidationResult(
            estado="SIN_METADATA",
            requiere_revision_humana=False,
            inconsistencias=[],
            resumen="Extracción directa desde foto (sin metadata ERP para contrastar).",
        )

    checks = [
        _check_color(metadata, color_cv, enriched),
        _check_linea(metadata, enriched),
        _check_es_conjunto(metadata, enriched, catalog),
        _check_tipo_prenda(metadata, enriched),
        _check_tipo_manga(metadata, enriched, catalog),
        _check_genero(metadata, enriched),
        _check_temporada(metadata, enriched),
    ]
    inconsistencias = [item for item in checks if item is not None]
    inconsistencias.sort(key=lambda item: SEVERITY_ORDER[item.severidad], reverse=True)

    requires_review = any(item.severidad in ("ALTA", "MEDIA") for item in inconsistencias)

    if requires_review:
        max_sev = inconsistencias[0].severidad
        prioridad = "URGENTE" if max_sev == "ALTA" else "NORMAL"
        campos = ", ".join(item.campo for item in inconsistencias)
        resumen = (
            f"Se detectaron {len(inconsistencias)} inconsistencia(s) "
            f"[severidad máxima: {max_sev}] en: {campos}. "
            "Requiere revisión humana antes de publicar."
        )
        return ValidationResult(
            estado="REVISAR",
            requiere_revision_humana=True,
            prioridad_revision=prioridad,
            inconsistencias=inconsistencias,
            resumen=resumen,
        )

    if inconsistencias:
        campos = ", ".join(item.campo for item in inconsistencias)
        resumen = (
            f"Aprobado con {len(inconsistencias)} observación(es) menor(es) (BAJA) en: {campos}."
        )
    else:
        resumen = "Sin inconsistencias detectadas entre la imagen y la metadata base. Listo para catálogo."

    return ValidationResult(
        estado="OK",
        requiere_revision_humana=False,
        inconsistencias=inconsistencias,
        resumen=resumen,
    )
