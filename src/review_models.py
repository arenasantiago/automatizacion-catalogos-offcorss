"""Módulo 7: Modelos locales especializados para auditoría visual y detección de inconsistencias.

Separa dos responsabilidades de control de calidad antes de revisión humana:
1. Modelo Auditor Visual (`run_visual_metadata_audit`):
   Recibe directamente la fotografía y la metadata entregada (ERP) para verificar
   campo por campo si la metadata coincide con la imagen (`CORRECTO`, `INCONSISTENTE`
   o `NO_VERIFICABLE`).
2. Modelo Detector de Inconsistencias (`run_inconsistency_detector`):
   Recibe toda la evidencia consolidada (metadata ERP, paleta CV, extracción VLM,
   auditoría visual campo por campo y reglas deterministas) para detectar
   contradicciones directas y sutiles, asignar prioridad (`URGENTE` / `NORMAL` / `NINGUNA`)
   y proponer acciones concretas al analista humano.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Literal, Optional, Sequence, get_args

import requests
from pydantic import BaseModel, Field, ValidationError

from src.schemas import (
    AlertLevel,
    AutoReviewReport,
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    FieldAuditCheck,
    FieldAuditStatus,
    GeneroCatalogo,
    ImageQualityCV,
    InconsistencyItem,
    InconsistencyModelReport,
    LineaCatalogo,
    PipelineOutput,
    ProductInputMetadata,
    RangoEdadCatalogo,
    ReviewPriority,
    SuggestedCorrection,
    TipoManga,
    ValidationResult,
    VisualMetadataAudit,
)
from src.vlm_inference import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT_SEC,
    VLMCombinedOutput,
    _compute_needed_num_ctx,
    _detect_output_quality_issues,
    _extract_json_text,
)

DEFAULT_VISUAL_AUDITOR_MODEL = os.getenv("OLLAMA_AUDITOR_MODEL", DEFAULT_MODEL)
DEFAULT_INCONSISTENCY_MODEL = os.getenv("OLLAMA_INCONSISTENCY_MODEL", DEFAULT_MODEL)

SEVERITY_ORDER = {"BAJA": 1, "MEDIA": 2, "ALTA": 3}
PRIORITY_ORDER = {"NINGUNA": 0, "NORMAL": 1, "URGENTE": 2}

# Campos de metadata ERP que se envían al auditor visual
_AUDITABLE_ERP_FIELDS = (
    "nombre_base",
    "tipo_prenda_base",
    "es_conjunto",
    "tipo_manga_base",
    "color_base",
    "genero_base",
    "rango_edad_base",
    "linea_base",
    "composicion_base",
    "temporada_base",
)


class _VisualFieldSchema(BaseModel):
    campo: str = Field(..., min_length=2)
    valor_metadata: str
    observado_en_imagen: str = Field(..., min_length=2)
    estado: FieldAuditStatus
    explicacion: str = Field(..., min_length=5)


class _VisualAuditResponseSchema(BaseModel):
    coincide_con_imagen: bool
    confianza: float = Field(..., ge=0.0, le=1.0)
    campos_verificados: List[_VisualFieldSchema] = Field(..., min_length=1)
    resumen_visual: str = Field(..., min_length=10)


class _InconsistencyItemSchema(BaseModel):
    campo: str = Field(..., min_length=2)
    valor_metadata: str
    valor_detectado: str
    severidad: Literal["BAJA", "MEDIA", "ALTA"]
    motivo: str = Field(..., min_length=6)


class _InconsistencyJudgeResponseSchema(BaseModel):
    requiere_revision_humana: bool
    prioridad_revision: ReviewPriority
    inconsistencias_detectadas: List[_InconsistencyItemSchema]
    contradicciones_sutiles: List[str]
    acciones_sugeridas: List[str] = Field(..., min_length=1, max_length=5)
    dictamen: str = Field(..., min_length=10)


VISUAL_AUDITOR_SYSTEM_PROMPT = (
    "Eres un auditor visual independiente de control de calidad de catálogo de moda infantil OFFCORSS.\n"
    "Tu ÚNICA tarea es contrastar la metadata entregada (ERP) directamente contra la foto real de la prenda.\n"
    "Responde SOLO un JSON válido y compacto en español (sin saltos de línea ni sangría extra).\n\n"
    "REGLAS ESTRICTAS:\n"
    "1. Evalúa CADA campo presente en la metadata ERP y devuelve una entrada en `campos_verificados`.\n"
    "2. Clasifica cada campo como:\n"
    "   - `CORRECTO`: lo que dice la metadata coincide claramente con la imagen.\n"
    "   - `INCONSISTENTE`: la imagen contradice la metadata (ej. color distinto, vestido vs conjunto, manga larga vs sin mangas, género opuesto).\n"
    "   - `NO_VERIFICABLE`: atributo que NO puede confirmarse solo viendo la foto (ej. `composicion_base` como '100% Algodón' o referencias internas).\n"
    "3. Apóyate en la paleta CV objetiva para no confundir tonos oscuros (negro vs azul marino).\n"
    "4. `coincide_con_imagen` debe ser `false` si existe al menos un campo `INCONSISTENTE` relevante.\n"
    "5. `confianza` debe ser un número entre 0.0 y 1.0 reflejando qué tan clara es la evidencia visual.\n"
    "6. NO inventes ni asumas que el ERP tiene la razón: la fuente de verdad visual es la fotografía."
)

INCONSISTENCY_JUDGE_SYSTEM_PROMPT = (
    "Eres un modelo juez especializado en detección de inconsistencias y triaje de revisión humana para el catálogo e-commerce OFFCORSS.\n"
    "Recibes en JSON: (a) metadata ERP original, (b) paleta y calidad CV determinista, (c) ficha extraída por VLM, "
    "(d) reporte del auditor visual campo por campo, y (e) alertas de reglas deterministas.\n"
    "Responde SOLO un JSON válido y compacto en español (sin saltos de línea ni sangría extra).\n\n"
    "REGLAS ESTRICTAS:\n"
    "1. Consolida TODAS las inconsistencias reales entre la metadata ERP y la prenda observada (sin duplicar ni inventar falsos positivos).\n"
    "2. Detecta también `contradicciones_sutiles` que las reglas simples no ven (ej. el nombre dice 'básico liso' pero la prenda tiene estampado gráfico; rango de edad '8-14 años' en un body de bebé; discrepancias entre descripción y foto).\n"
    "3. Ignora campos `NO_VERIFICABLE` como composición textil a menos que haya evidencia directa contradictoria.\n"
    "4. Asigna `prioridad_revision`:\n"
    "   - `URGENTE`: error grave que impediría publicar en e-commerce (color principal distinto, prenda equivocada, conjunto vs individual, foto no corresponde al SKU).\n"
    "   - `NORMAL`: desajuste moderado o sutil que conviene validar (tipo de manga, género, categoría cercana, nombre impreciso).\n"
    "   - `NINGUNA`: sin inconsistencias accionables, apto para publicar.\n"
    "5. `requiere_revision_humana` debe ser `true` si `prioridad_revision` es `URGENTE` o `NORMAL`.\n"
    "6. Incluye 1 a 5 `acciones_sugeridas` concretas para el analista humano (ej. 'Corregir color_base a Negro en ERP', 'Verificar si la foto corresponde al SKU')."
)


def _extract_erp_dict(metadata: ProductInputMetadata) -> Dict[str, object]:
    """Extrae únicamente los campos ERP no vacíos para auditar contra la imagen."""
    raw = metadata.model_dump()
    result: Dict[str, object] = {}
    for field in _AUDITABLE_ERP_FIELDS:
        val = raw.get(field)
        if isinstance(val, str):
            if val.strip():
                result[field] = val.strip()
        elif val is not None:
            result[field] = val
    return result


def _call_ollama_structured(
    messages: List[dict],
    schema_model: type[BaseModel],
    model: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    num_ctx: int = 3072,
    num_predict: int = 1000,
    keep_alive: str = "10m",
    use_json_schema: bool = True,
) -> tuple[BaseModel, float]:
    """Invoca `/api/chat` en Ollama con JSON Schema estricto y fallback seguro a `format='json'`."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    active_format: object = schema_model.model_json_schema() if use_json_schema else "json"
    active_num_ctx = max(num_ctx, 4096)

    def _make_payload(fmt: object, current_ctx: int) -> dict:
        return {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "format": fmt,
            "options": {
                "temperature": 0.05,
                "num_ctx": current_ctx,
                "num_predict": num_predict,
            },
            "messages": messages,
        }

    last_error: Optional[Exception] = None
    last_raw = ""
    start_time = time.perf_counter()

    for attempt in range(1, max_retries + 2):
        try:
            call_messages = list(messages)
            if attempt > 1 and last_error is not None:
                if last_raw:
                    call_messages.append({"role": "assistant", "content": last_raw[:1200]})
                call_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"ERROR DETECTADO EN TU RESPUESTA ANTERIOR: {last_error}\n"
                            "Corrige ese error y devuelve el JSON completo, válido y compacto."
                        ),
                    }
                )

            payload_now = _make_payload(active_format, active_num_ctx)
            payload_now["messages"] = call_messages
            response = requests.post(endpoint, json=payload_now, timeout=timeout)
            if response.status_code == 400:
                needed_ctx = _compute_needed_num_ctx(response.text, active_num_ctx, num_predict)
                if needed_ctx is not None:
                    active_num_ctx = needed_ctx
                    payload_now = _make_payload(active_format, active_num_ctx)
                    payload_now["messages"] = call_messages
                    response = requests.post(endpoint, json=payload_now, timeout=timeout)
            if response.status_code == 400 and active_format != "json":
                err_lower = response.text.lower()
                if "format" in err_lower or "schema" in err_lower or "json" in err_lower:
                    active_format = "json"
                    payload_now = _make_payload("json", active_num_ctx)
                    payload_now["messages"] = call_messages
                    response = requests.post(endpoint, json=payload_now, timeout=timeout)

            if not response.ok:
                detail = response.text.strip()[:400]
                raise ValueError(f"Ollama devolvió HTTP {response.status_code}: {detail}")

            body = response.json()
            raw_content = body.get("message", {}).get("content", "")
            last_raw = raw_content
            if not raw_content:
                raise ValueError("Ollama devolvió una respuesta vacía en message.content.")

            cleaned = _extract_json_text(raw_content)
            parsed = schema_model.model_validate_json(cleaned)
            elapsed = round(time.perf_counter() - start_time, 2)
            return parsed, elapsed
        except (requests.RequestException, json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt <= max_retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Falló la ejecución del modelo local '{model}' tras {max_retries + 1} intentos: {last_error}"
    ) from last_error


class _SuggestedCorrectionSchema(BaseModel):
    campo: str = Field(..., min_length=2)
    valor_actual: str
    mejora_sugerida: str = Field(..., min_length=1)
    severidad: Literal["BAJA", "MEDIA", "ALTA"]
    motivo: str = Field(..., min_length=6)


class _AutoReviewResponseSchema(BaseModel):
    requiere_revision: bool
    nivel_alerta: AlertLevel
    resumen_alerta: str = Field(..., min_length=10)
    errores_detectados: List[_SuggestedCorrectionSchema]


AUTO_ERROR_CHECKER_SYSTEM_PROMPT = (
    "Eres un revisor automático interno de control de calidad visual para el catálogo digital OFFCORSS.\n"
    "Tu misión es revisar TODA la metadata enriquecida y ficha comercial generada frente a la foto real, "
    "y detectar cualquier dato posiblemente inconsistente o mejorable antes de pasar a producción.\n"
    "Responde SOLO un JSON válido y compacto en español (sin saltos de línea ni sangría extra).\n\n"
    "DEBES AUDITAR TODOS LOS CAMPOS DE LA METADATA ENRIQUECIDA Y FICHA:\n"
    "- Clasificación: `tipo_prenda`, `linea`, `es_conjunto`, `piezas_detectadas`, `genero_sugerido`, `rango_edad_sugerido`.\n"
    "- Diseño y atributos: `tipo_manga`, `tipo_cuello`, `silueta_fit`, `estampado_patron`, `detalles_visibles`, `estilo`, `ocasion_de_uso`, `temporada`.\n"
    "- Color y combinación: `color_dominante`, `colores_secundarios`, `sugerencia_combinacion` (contrastados contra la paleta real CV).\n"
    "- Ficha comercial: `nombre_comercial`, `descripcion_corta`, `atributos_destacados`, `bullets`, `palabras_clave_seo`.\n\n"
    "REGLAS ESTRICTAS:\n"
    "1. Verifica con especial rigor cada campo contra la imagen: por ejemplo, que no confunda etapa/edad "
    "(`Bebé niño`/`Bebé niña` 0-24 meses vs `Niño`/`Niña` 2-7 u 8-14 años), línea (`Body - one piece` vs `Ropa interior`, "
    "`Sets y conjuntos` vs prenda individual), mangas, cuello, estampado, detalles visibles, colores, estilo real o título genérico.\n"
    "2. Reporta ÚNICAMENTE inconsistencias reales o mejoras concretas y verificables en la foto (no inventes cambios innecesarios).\n"
    "3. En `campo`, usa exactamente el nombre del campo afectado.\n"
    "4. En `resumen_alerta`, escribe un mensaje claro y directo para revisión humana "
    "(ej. 'He detectado información posiblemente inconsistente en género, línea y estilo; revisa los cambios sugeridos antes de publicar.').\n"
    "5. Si toda la metadata enriquecida coincide con la foto, devuelve `requiere_revision: false`, `nivel_alerta: 'OK'` y `errores_detectados: []`."
)


def run_automatic_error_checker(
    image_base64: str,
    color_cv: ColorInfo,
    catalogo: CatalogCopy,
    enriched: EnrichedMetadata,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    use_json_schema: bool = True,
) -> AutoReviewReport:
    """2.º prompt automático (por debajo): revisa TODA la metadata enriquecida contra la imagen."""
    palette_str = (
        ", ".join(f"{s.nombre_aproximado} ({s.porcentaje:.1f}%)" for s in color_cv.paleta)
        if color_cv.paleta
        else f"{color_cv.nombre_aproximado} ({color_cv.hex})"
    )
    generated_snapshot = {
        "catalogo": catalogo.model_dump(),
        "metadata_enriquecida": enriched.model_dump(),
    }
    deterministic_hints = _detect_output_quality_issues(
        VLMCombinedOutput(catalogo=catalogo, metadata_enriquecida=enriched),
        color_cv=color_cv,
    )
    hints_block = (
        "\n- Señales automáticas previas detectadas: " + " | ".join(deterministic_hints)
        if deterministic_hints
        else ""
    )

    user_prompt = (
        "Inspecciona la fotografía adjunta y audita TODOS los campos de la metadata enriquecida y ficha comercial "
        "para detectar información posiblemente inconsistente antes de pasar a producción.\n"
        f"- Paleta real de color (CV): {palette_str}.\n"
        f"- Valores válidos cerrados: genero_sugerido={list(get_args(GeneroCatalogo))}; "
        f"rango_edad_sugerido={list(get_args(RangoEdadCatalogo))}; "
        f"tipo_manga={list(get_args(TipoManga))}; "
        f"linea={list(get_args(LineaCatalogo))}.\n"
        f"- Ficha y metadata enriquecida completa a verificar:\n{json.dumps(generated_snapshot, ensure_ascii=False)}"
        f"{hints_block}\n\n"
        "Devuelve el JSON con todos los posibles errores encontrados, la mejora sugerida exacta y el resumen de alerta."
    )

    messages = [
        {"role": "system", "content": AUTO_ERROR_CHECKER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt, "images": [image_base64]},
    ]
    parsed, elapsed = _call_ollama_structured(
        messages=messages,
        schema_model=_AutoReviewResponseSchema,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        num_ctx=3072,
        num_predict=900,
        use_json_schema=use_json_schema,
    )
    assert isinstance(parsed, _AutoReviewResponseSchema)

    errores = [
        SuggestedCorrection(
            campo=e.campo.strip(),
            valor_actual=e.valor_actual.strip(),
            mejora_sugerida=e.mejora_sugerida.strip(),
            severidad=e.severidad,
            motivo=e.motivo.strip(),
        )
        for e in parsed.errores_detectados
        if e.valor_actual.strip().lower() != e.mejora_sugerida.strip().lower()
    ]
    errores.sort(key=lambda it: SEVERITY_ORDER[it.severidad], reverse=True)

    nivel: AlertLevel = parsed.nivel_alerta
    if any(e.severidad == "ALTA" for e in errores):
        nivel = "CRITICO"
    elif errores and nivel == "OK":
        nivel = "VERIFICAR"
    elif not errores:
        nivel = "OK"

    requiere_rev = bool(errores) or parsed.requiere_revision
    resumen = parsed.resumen_alerta.strip()
    if not errores and not requiere_rev:
        resumen = resumen or "Verificación automática aprobada: la metadata coincide con la imagen."

    return AutoReviewReport(
        requiere_revision=requiere_rev,
        nivel_alerta=nivel,
        resumen_alerta=resumen,
        errores_detectados=errores,
        modelo_usado=model,
        tiempo_verificacion_seg=elapsed,
    )


def apply_suggested_corrections(
    output: PipelineOutput,
    corrections: Sequence[SuggestedCorrection],
) -> tuple[PipelineOutput, List[Dict[str, str]]]:
    """Aplica de forma segura las mejoras sugeridas por el verificador automático sobre el PipelineOutput."""
    enr_updates: Dict[str, object] = {}
    cat_updates: Dict[str, object] = {}
    applied_changes: List[Dict[str, str]] = []

    allowed_generos = {v.lower(): v for v in get_args(GeneroCatalogo)}
    allowed_edades = {v.lower(): v for v in get_args(RangoEdadCatalogo)}
    allowed_lineas = {v.lower(): v for v in get_args(LineaCatalogo)}
    allowed_mangas = {v.lower(): v for v in get_args(TipoManga)}

    enr = output.metadata_enriquecida
    cat = output.catalogo

    for item in corrections:
        field = item.campo.strip().lower()
        suggested = item.mejora_sugerida.strip()
        if not suggested:
            continue

        if field in {"genero", "genero_sugerido"}:
            matched = allowed_generos.get(suggested.lower())
            if matched and matched != enr.genero_sugerido:
                enr_updates["genero_sugerido"] = matched
                applied_changes.append({"Campo": "Género sugerido", "Antes": enr.genero_sugerido, "Aplicado": matched})
        elif field in {"rango_edad", "rango_edad_sugerido", "edad"}:
            matched = allowed_edades.get(suggested.lower())
            if matched and matched != enr.rango_edad_sugerido:
                enr_updates["rango_edad_sugerido"] = matched
                applied_changes.append({"Campo": "Rango de edad", "Antes": enr.rango_edad_sugerido, "Aplicado": matched})
        elif field in {"linea", "linea_catalogo"}:
            matched = allowed_lineas.get(suggested.lower())
            if matched and matched != enr.linea:
                enr_updates["linea"] = matched
                applied_changes.append({"Campo": "Línea de catálogo", "Antes": enr.linea, "Aplicado": matched})
        elif field in {"tipo_manga", "manga"}:
            matched = allowed_mangas.get(suggested.lower())
            if matched and matched != enr.tipo_manga:
                enr_updates["tipo_manga"] = matched
                applied_changes.append({"Campo": "Tipo de manga", "Antes": enr.tipo_manga, "Aplicado": matched})
        elif field == "es_conjunto":
            low = suggested.lower()
            if low in {"true", "sí", "si", "conjunto"}:
                val = True
            elif low in {"false", "no", "individual"}:
                val = False
            else:
                continue
            if val != enr.es_conjunto:
                enr_updates["es_conjunto"] = val
                applied_changes.append({"Campo": "¿Es conjunto?", "Antes": str(enr.es_conjunto), "Aplicado": str(val)})
        elif field in {"tipo_prenda", "tipo_cuello", "silueta_fit", "estampado_patron", "estilo", "ocasion_de_uso", "temporada", "color_dominante", "sugerencia_combinacion"}:
            prev_val = str(getattr(enr, field))
            if suggested != prev_val:
                enr_updates[field] = suggested
                applied_changes.append({"Campo": field, "Antes": prev_val, "Aplicado": suggested})
        elif field in {"piezas_detectadas", "colores_secundarios", "detalles_visibles"}:
            new_list = [x.strip() for x in suggested.split(",") if x.strip()]
            prev_list = list(getattr(enr, field))
            if new_list and new_list != prev_list:
                enr_updates[field] = new_list
                applied_changes.append(
                    {"Campo": field, "Antes": ", ".join(prev_list) or "—", "Aplicado": ", ".join(new_list)}
                )
        elif field in {"atributos_destacados", "bullets", "palabras_clave_seo"}:
            new_list = [x.strip() for x in suggested.split(",") if x.strip()]
            prev_list = list(getattr(cat, field))
            if new_list and new_list != prev_list:
                cat_updates[field] = new_list
                applied_changes.append(
                    {"Campo": field, "Antes": ", ".join(prev_list) or "—", "Aplicado": ", ".join(new_list)}
                )
        elif field in {"nombre_comercial", "descripcion_corta"}:
            prev_val = str(getattr(cat, field))
            if suggested != prev_val:
                cat_updates[field] = suggested
                applied_changes.append({"Campo": field, "Antes": prev_val, "Aplicado": suggested})

    new_enr = enr.model_copy(update=enr_updates) if enr_updates else enr
    new_cat = cat.model_copy(update=cat_updates) if cat_updates else cat
    new_review = AutoReviewReport(
        requiere_revision=False,
        nivel_alerta="OK",
        resumen_alerta=(
            f"Mejoras sugeridas aplicadas ({len(applied_changes)} campo/s corregido/s). Lista para catálogo."
            if applied_changes
            else "Verificación revisada por el equipo."
        ),
        errores_detectados=[],
        modelo_usado=output.revision_automatica.modelo_usado if output.revision_automatica else output.modelo_usado,
        tiempo_verificacion_seg=output.revision_automatica.tiempo_verificacion_seg if output.revision_automatica else 0.0,
    )
    updated_output = output.model_copy(
        update={
            "catalogo": new_cat,
            "metadata_enriquecida": new_enr,
            "revision_automatica": new_review,
        }
    )
    return updated_output, applied_changes


def run_visual_metadata_audit(
    image_base64: str,
    metadata: ProductInputMetadata,
    color_cv: ColorInfo,
    model: str = DEFAULT_VISUAL_AUDITOR_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    use_json_schema: bool = True,
) -> VisualMetadataAudit:
    """Modelo Auditor Visual: verifica directamente si la metadata ERP coincide con la imagen."""
    erp_dict = _extract_erp_dict(metadata)
    if not erp_dict:
        return VisualMetadataAudit(
            coincide_con_imagen=True,
            confianza=1.0,
            campos_verificados=[],
            resumen_visual="No se suministraron campos de metadata ERP para auditar contra la imagen.",
            modelo_usado=model,
            tiempo_inferencia_seg=0.0,
        )

    palette_str = (
        ", ".join(f"{s.nombre_aproximado} ({s.porcentaje:.1f}%)" for s in color_cv.paleta)
        if color_cv.paleta
        else f"{color_cv.nombre_aproximado} ({color_cv.hex})"
    )
    user_prompt = (
        f"Audita visualmente la foto adjunta para el SKU '{metadata.sku}'.\n"
        f"- Paleta real medida por CV: {palette_str}.\n"
        f"- Metadata ERP registrada a verificar:\n{json.dumps(erp_dict, ensure_ascii=False)}\n\n"
        "Revisa cada campo de la metadata ERP contra lo que ves en la imagen y devuelve el JSON solicitado."
    )

    messages = [
        {"role": "system", "content": VISUAL_AUDITOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt, "images": [image_base64]},
    ]
    parsed, elapsed = _call_ollama_structured(
        messages=messages,
        schema_model=_VisualAuditResponseSchema,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        num_ctx=3072,
        num_predict=1000,
        use_json_schema=use_json_schema,
    )
    assert isinstance(parsed, _VisualAuditResponseSchema)

    checks = [
        FieldAuditCheck(
            campo=c.campo.strip(),
            valor_metadata=c.valor_metadata.strip(),
            observado_en_imagen=c.observado_en_imagen.strip(),
            estado=c.estado,
            explicacion=c.explicacion.strip(),
        )
        for c in parsed.campos_verificados
    ]
    has_inconsistent = any(c.estado == "INCONSISTENTE" for c in checks)
    coincide = False if has_inconsistent else parsed.coincide_con_imagen

    return VisualMetadataAudit(
        coincide_con_imagen=coincide,
        confianza=round(float(parsed.confianza), 2),
        campos_verificados=checks,
        resumen_visual=parsed.resumen_visual.strip(),
        modelo_usado=model,
        tiempo_inferencia_seg=elapsed,
    )


def run_inconsistency_detector(
    metadata: ProductInputMetadata,
    color_cv: ColorInfo,
    enriched: Optional[EnrichedMetadata] = None,
    catalog: Optional[CatalogCopy] = None,
    calidad_cv: Optional[ImageQualityCV] = None,
    visual_audit: Optional[VisualMetadataAudit] = None,
    rule_validation: Optional[ValidationResult] = None,
    model: str = DEFAULT_INCONSISTENCY_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 1,
    use_json_schema: bool = True,
) -> InconsistencyModelReport:
    """Modelo Juez Detector de Inconsistencias: analiza todas las evidencias para triaje humano."""
    erp_dict = _extract_erp_dict(metadata)
    if not erp_dict:
        return InconsistencyModelReport(
            requiere_revision_humana=False,
            prioridad_revision="NINGUNA",
            inconsistencias_detectadas=[],
            contradicciones_sutiles=[],
            acciones_sugeridas=["Sin metadata ERP de entrada; revisar únicamente la ficha generada."],
            dictamen="No hay metadata ERP para contrastar en búsqueda de inconsistencias.",
            modelo_usado=model,
            tiempo_inferencia_seg=0.0,
        )

    evidence: Dict[str, object] = {
        "sku": metadata.sku,
        "metadata_erp": erp_dict,
        "color_cv": color_cv.model_dump(),
    }
    if calidad_cv is not None:
        evidence["calidad_foto_cv"] = {
            "resolucion": calidad_cv.resolucion,
            "nivel_calidad": calidad_cv.nivel_calidad,
            "fondo_uniforme": calidad_cv.fondo_uniforme,
        }
    if enriched is not None:
        evidence["extraccion_vlm"] = enriched.model_dump()
    if catalog is not None:
        evidence["ficha_comercial_vlm"] = {
            "nombre_comercial": catalog.nombre_comercial,
            "descripcion_corta": catalog.descripcion_corta,
        }
    if visual_audit is not None:
        evidence["auditoria_visual_imagen_vs_metadata"] = {
            "coincide_con_imagen": visual_audit.coincide_con_imagen,
            "confianza": visual_audit.confianza,
            "resumen_visual": visual_audit.resumen_visual,
            "campos_verificados": [c.model_dump() for c in visual_audit.campos_verificados],
        }
    if rule_validation is not None:
        evidence["reglas_deterministas"] = {
            "estado": rule_validation.estado,
            "inconsistencias": [i.model_dump() for i in rule_validation.inconsistencias],
        }

    user_prompt = (
        "Analiza la siguiente evidencia multimodal y emite tu dictamen estructurado "
        "de inconsistencias y prioridad de revisión humana:\n"
        f"{json.dumps(evidence, ensure_ascii=False)}"
    )

    messages = [
        {"role": "system", "content": INCONSISTENCY_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    parsed, elapsed = _call_ollama_structured(
        messages=messages,
        schema_model=_InconsistencyJudgeResponseSchema,
        model=model,
        ollama_url=ollama_url,
        timeout=timeout,
        max_retries=max_retries,
        num_ctx=3072,
        num_predict=1000,
        use_json_schema=use_json_schema,
    )
    assert isinstance(parsed, _InconsistencyJudgeResponseSchema)

    items = [
        InconsistencyItem(
            campo=i.campo.strip(),
            valor_metadata=i.valor_metadata.strip(),
            valor_detectado=i.valor_detectado.strip(),
            severidad=i.severidad,
            motivo=i.motivo.strip(),
        )
        for i in parsed.inconsistencias_detectadas
    ]
    items.sort(key=lambda it: SEVERITY_ORDER[it.severidad], reverse=True)

    sutiles = [s.strip() for s in parsed.contradicciones_sutiles if s.strip()]
    acciones = [a.strip() for a in parsed.acciones_sugeridas if a.strip()]

    # Garantizar coherencia entre severidades, prioridad y bandera de revisión humana
    prioridad: ReviewPriority = parsed.prioridad_revision
    if any(i.severidad == "ALTA" for i in items):
        prioridad = "URGENTE"
    elif (any(i.severidad == "MEDIA" for i in items) or sutiles) and prioridad == "NINGUNA":
        prioridad = "NORMAL"

    requiere_rev = parsed.requiere_revision_humana or (prioridad != "NINGUNA")

    return InconsistencyModelReport(
        requiere_revision_humana=requiere_rev,
        prioridad_revision=prioridad,
        inconsistencias_detectadas=items,
        contradicciones_sutiles=sutiles,
        acciones_sugeridas=acciones,
        dictamen=parsed.dictamen.strip(),
        modelo_usado=model,
        tiempo_inferencia_seg=elapsed,
    )


def _normalize_field_key(campo: str) -> str:
    """Normaliza nombres de campo para fusionar hallazgos de reglas y modelos IA."""
    key = campo.strip().lower()
    aliases = {
        "color_base": "color",
        "linea_base": "linea",
        "tipo_prenda_base": "tipo_prenda",
        "tipo_manga_base": "tipo_manga",
        "genero_base": "genero",
        "temporada_base": "temporada",
        "rango_edad_base": "rango_edad",
        "nombre_base": "nombre",
    }
    return aliases.get(key, key)


def combine_validation_with_ai_models(
    rule_validation: ValidationResult,
    visual_audit: Optional[VisualMetadataAudit] = None,
    inconsistency_report: Optional[InconsistencyModelReport] = None,
) -> ValidationResult:
    """Consolida reglas deterministas + Auditor Visual IA + Juez Detector en un solo ValidationResult."""
    if rule_validation.estado == "SIN_METADATA" and visual_audit is None and inconsistency_report is None:
        return rule_validation

    merged_by_key: Dict[str, InconsistencyItem] = {}

    def _register(item: InconsistencyItem) -> None:
        key = _normalize_field_key(item.campo)
        existing = merged_by_key.get(key)
        if existing is None or SEVERITY_ORDER[item.severidad] > SEVERITY_ORDER[existing.severidad]:
            merged_by_key[key] = item

    # 1. Reglas deterministas base
    for inc in rule_validation.inconsistencias:
        _register(inc)

    # 2. Hallazgos del Modelo Auditor Visual (campos INCONSISTENTE)
    if visual_audit is not None:
        for check in visual_audit.campos_verificados:
            if check.estado == "INCONSISTENTE":
                norm_field = _normalize_field_key(check.campo)
                sev: Literal["BAJA", "MEDIA", "ALTA"] = (
                    "ALTA"
                    if norm_field in {"color", "linea", "tipo_prenda", "es_conjunto"}
                    else "MEDIA"
                )
                _register(
                    InconsistencyItem(
                        campo=norm_field,
                        valor_metadata=check.valor_metadata,
                        valor_detectado=check.observado_en_imagen,
                        severidad=sev,
                        motivo=f"[Auditor Visual IA] {check.explicacion}",
                    )
                )

    # 3. Hallazgos del Modelo Juez Detector de Inconsistencias
    if inconsistency_report is not None:
        for inc in inconsistency_report.inconsistencias_detectadas:
            _register(inc)

    merged_items = sorted(
        merged_by_key.values(),
        key=lambda it: SEVERITY_ORDER[it.severidad],
        reverse=True,
    )

    # Prioridad y decisión final para revisión humana
    prioridad: ReviewPriority = "NINGUNA"
    if any(i.severidad == "ALTA" for i in merged_items):
        prioridad = "URGENTE"
    elif any(i.severidad == "MEDIA" for i in merged_items):
        prioridad = "NORMAL"

    if inconsistency_report is not None and PRIORITY_ORDER[inconsistency_report.prioridad_revision] > PRIORITY_ORDER[prioridad]:
        prioridad = inconsistency_report.prioridad_revision

    visual_flagged = visual_audit is not None and not visual_audit.coincide_con_imagen
    judge_flagged = inconsistency_report is not None and inconsistency_report.requiere_revision_humana
    requires_review = (
        rule_validation.requiere_revision_humana
        or visual_flagged
        or judge_flagged
        or prioridad != "NINGUNA"
    )
    if requires_review and prioridad == "NINGUNA":
        prioridad = "NORMAL"

    acciones: List[str] = []
    if inconsistency_report is not None:
        acciones.extend(inconsistency_report.acciones_sugeridas)
    if not acciones and requires_review:
        acciones.append(
            "Revisar en ERP los campos marcados como inconsistentes y confirmar la fotografía asignada al SKU."
        )

    if requires_review:
        estado: Literal["OK", "REVISAR", "SIN_METADATA"] = "REVISAR"
        campos_txt = ", ".join(i.campo for i in merged_items) or "verificación visual"
        if inconsistency_report is not None and inconsistency_report.dictamen:
            resumen = (
                f"[Prioridad {prioridad}] {inconsistency_report.dictamen} "
                f"(Hallazgos en: {campos_txt})."
            )
        else:
            resumen = (
                f"[Prioridad {prioridad}] Revisión humana requerida por hallazgos en: {campos_txt}."
            )
    else:
        estado = "OK"
        if inconsistency_report is not None and inconsistency_report.dictamen:
            resumen = inconsistency_report.dictamen
        elif visual_audit is not None and visual_audit.resumen_visual:
            resumen = visual_audit.resumen_visual
        else:
            resumen = rule_validation.resumen

    return ValidationResult(
        estado=estado,
        requiere_revision_humana=requires_review,
        prioridad_revision=prioridad,
        inconsistencias=merged_items,
        resumen=resumen,
        auditoria_visual_ia=visual_audit,
        analisis_inconsistencias_ia=inconsistency_report,
        acciones_revision_humana=acciones,
    )
