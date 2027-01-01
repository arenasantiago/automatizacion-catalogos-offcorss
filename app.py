"""Interfaz local paso a paso en Streamlit para la catalogación desde foto — OFFCORSS.

Flujo centrado y secuencial enfocado en el resultado del producto (100% local):
1. Cargar fotos: 1 prenda o lote completo (p. ej. 40 prendas) y ejecutar análisis visual
   con verificación automática de inconsistencias en segundo plano sobre toda la metadata.
2. Metadata y revisión: alerta de posibles inconsistencias, aplicación en 1 clic,
   retroalimentación con nuevo prompt, edición manual y checklist rápido de lote.
3. Vista E-Commerce: card y vitrina ajustadas a https://www.offcorss.com/ (solo después
   de la inferencia) listas para descargar.
4. Decisión y catálogo: marcar para agregar al catálogo o enviar a revisión humana y
   descargar la metadata ajustada lista para integración.

Ejecución local:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, get_args

import streamlit as st

from run_pipeline import process_image
from src.analysis_store import (
    DEFAULT_STORE_DIR,
    delete_analyzed_item,
    load_analyzed_items,
    save_analyzed_item,
)
from src.ecommerce_assets import (
    OFFCORSS_BRAND,
    OFFCORSS_PRESETS,
    BgMode,
    ExportFormat,
    FitMode,
    FormattedAsset,
    PresetKey,
    build_ecommerce_zip_bundle,
    estimate_sizes_for_age,
    evaluate_visual_model_risks,
    format_cop_price,
    format_image_for_offcorss,
    generate_controlled_visual_variations,
)
from src.exporter import export_csv
from src.hardware_selector import (
    detect_hardware_profile,
    install_recommended_model,
    recommend_model_for_hardware,
    resolve_active_ollama_model,
)
from src.ingestion import build_sku_from_filename, discover_images, ingest_image, load_metadata
from src.review_models import apply_suggested_corrections, run_automatic_error_checker
from src.schemas import (
    AutoReviewReport,
    ColorInfo,
    ColorSwatch,
    EnrichedMetadata,
    GeneroCatalogo,
    LineaCatalogo,
    PhotoAssessment,
    PipelineOutput,
    RangoEdadCatalogo,
    TipoManga,
)
from src.vision_cv import analyze_color_clusters, analyze_image_quality
from src.vlm_inference import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLM_IMAGE_MAX_SIZE,
    VLMCombinedOutput,
    _detect_output_quality_issues,
    check_ollama_health,
    prepare_vlm_image_bundle,
    refine_vlm_with_error_feedback,
)

INPUT_DIR = Path("data/input")
OUTPUT_DIR = Path("data/output")
DOCS_DIR = Path("docs")
PILOT_DOC_FILE = DOCS_DIR / "propuesta_piloto.md"

STEP_UPLOAD = "1. Cargar fotos"
STEP_REVIEW = "2. Metadata y revisión"
STEP_ECOM = "3. Vista E-Commerce"
STEP_DECISION = "4. Decisión y catálogo"
STEPS = [STEP_UPLOAD, STEP_REVIEW, STEP_ECOM, STEP_DECISION]

DECISION_LABELS = {
    "pendiente": "⏳ Pendiente",
    "catalogo": "✅ En catálogo",
    "revision_humana": "🔍 Revisión humana",
}

st.set_page_config(
    page_title="OFFCORSS — Catalogación desde Foto",
    page_icon="👕",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def _init_session_state() -> None:
    if "batch_items" not in st.session_state:
        st.session_state["batch_items"] = load_analyzed_items(DEFAULT_STORE_DIR)
    if "active_item_idx" not in st.session_state:
        st.session_state["active_item_idx"] = 0
    if "active_step" not in st.session_state:
        st.session_state["active_step"] = STEP_UPLOAD
    if "last_valid_step" not in st.session_state:
        st.session_state["last_valid_step"] = STEP_UPLOAD

    # Aplicar transiciones de paso pendientes ANTES de instanciar el segmented_control
    pending_step = st.session_state.pop("pending_step", None)
    if pending_step in STEPS:
        st.session_state["active_step"] = pending_step
        st.session_state["last_valid_step"] = pending_step


def _set_step(step: str) -> None:
    """Programa el cambio de paso de forma segura para evitar mutar la key tras instanciar el widget."""
    st.session_state["pending_step"] = step
    st.session_state["last_valid_step"] = step


def _persist_item(item: Dict[str, object]) -> None:
    """Guarda en disco los cambios del ítem (imagen, metadata, revisión y decisión)."""
    saved = save_analyzed_item(
        output=item["output"],  # type: ignore[arg-type]
        image_bytes=item["image_bytes"],  # type: ignore[arg-type]
        plot_path=item.get("plot_path"),  # type: ignore[arg-type]
        decision=str(item.get("decision", "pendiente")),
        decision_note=str(item.get("decision_note", "")),
        status_tag=str(item.get("status_tag", "")),
        original_output=item.get("original_output"),  # type: ignore[arg-type]
        store_dir=DEFAULT_STORE_DIR,
    )
    item["saved_image_path"] = saved["saved_image_path"]
    item["analyzed_at"] = saved["analyzed_at"]


def _upsert_session_item(saved_item: Dict[str, object]) -> int:
    """Inserta o actualiza la prenda en session_state preservando el historial guardado."""
    items: List[Dict[str, object]] = list(st.session_state.get("batch_items", []))
    new_sku = saved_item["output"].sku.lower()  # type: ignore[union-attr]
    for idx, existing in enumerate(items):
        if existing["output"].sku.lower() == new_sku:  # type: ignore[union-attr]
            items[idx] = saved_item
            st.session_state["batch_items"] = items
            return idx
    items.insert(0, saved_item)
    st.session_state["batch_items"] = items
    return 0


def _set_active_idx(idx: int) -> None:
    items = st.session_state.get("batch_items", [])
    if items:
        st.session_state["active_item_idx"] = max(0, min(idx, len(items) - 1))


def _list_sample_images() -> List[Path]:
    if not INPUT_DIR.is_dir():
        return []
    try:
        return discover_images(INPUT_DIR)
    except (FileNotFoundError, ValueError):
        return []


def _output_to_csv_bytes(outputs: List[PipelineOutput]) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = export_csv(outputs, Path(tmp_dir) / "catalogo_export.csv")
        return csv_path.read_bytes()


def _has_alerts(output: PipelineOutput) -> bool:
    rev = output.revision_automatica
    return bool(rev is not None and (rev.requiere_revision or rev.errores_detectados))


def _alert_count(output: PipelineOutput) -> int:
    rev = output.revision_automatica
    if rev is None:
        return 0
    return len(rev.errores_detectados)


def _render_palette_cards(color_cv: ColorInfo) -> None:
    """Renderiza la paleta cromática real extraída por visión computacional."""
    swatches: List[ColorSwatch] = color_cv.paleta or [
        ColorSwatch(
            hex=color_cv.hex,
            nombre_aproximado=color_cv.nombre_aproximado,
            rgb=color_cv.rgb,
            porcentaje=color_cv.porcentaje_dominante,
        )
    ]

    for idx, swatch in enumerate(swatches):
        name_safe = html.escape(swatch.nombre_aproximado)
        hex_safe = html.escape(swatch.hex)
        badge = " · Principal" if idx == 0 else ""
        pct = max(0.0, min(100.0, swatch.porcentaje))
        st.markdown(
            f"""
            <div style="
                display:flex;
                align-items:center;
                gap:12px;
                padding:8px 12px;
                border:1px solid rgba(128,128,128,0.24);
                border-radius:10px;
                background:rgba(128,128,128,0.04);
                margin-bottom:8px;
            ">
                <div style="
                    width:34px;
                    height:34px;
                    border-radius:8px;
                    background:{hex_safe};
                    border:2px solid rgba(0,0,0,0.2);
                    flex-shrink:0;
                "></div>
                <div style="flex:1;min-width:0;line-height:1.3;">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                        <span style="font-weight:700;font-size:0.90rem;">{name_safe}{badge}</span>
                        <span style="font-weight:700;font-size:0.82rem;opacity:0.85;">{pct:.1f}%</span>
                    </div>
                    <div style="font-family:monospace;font-size:0.78rem;opacity:0.8;">
                        {hex_safe} · RGB({swatch.rgb[0]}, {swatch.rgb[1]}, {swatch.rgb[2]})
                    </div>
                    <div style="height:4px;border-radius:4px;background:rgba(128,128,128,0.18);margin-top:4px;overflow:hidden;">
                        <div style="width:{pct:.1f}%;height:100%;background:{hex_safe};"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_chips(items: List[str], bg: str = "rgba(25,118,210,0.12)") -> None:
    if not items:
        st.caption("—")
        return
    chips_html = " ".join(
        f'<span style="display:inline-block;padding:3px 10px;margin:2px 5px 4px 0;'
        f'border-radius:14px;background:{bg};font-size:0.84rem;">'
        f"{html.escape(item)}</span>"
        for item in items
    )
    st.markdown(chips_html, unsafe_allow_html=True)


def _render_severity_badge(severidad: str) -> str:
    colors = {
        "ALTA": ("#D32F2F", "#FFEBEE"),
        "MEDIA": ("#ED6C02", "#FFF3E0"),
        "BAJA": ("#0288D1", "#E1F5FE"),
    }
    fg, bg = colors.get(severidad, ("#424242", "#EEEEEE"))
    return (
        f'<span style="background:{bg};color:{fg};font-weight:700;'
        f'padding:2px 8px;border-radius:12px;font-size:0.76rem;">{html.escape(severidad)}</span>'
    )


def _build_offcorss_card_html(
    data_uri: str,
    eyebrow: str,
    title: str,
    price_regular: int,
    discount_pct: int = 0,
    sizes: Optional[List[str]] = None,
    show_sizes_bar: bool = True,
    show_quick_add: bool = True,
    badge_tag: str = "",
    highlight: bool = False,
) -> str:
    """Construye el HTML de una card fiel al diseño real de https://www.offcorss.com/."""
    eyebrow_safe = html.escape((eyebrow or "MODA").upper())
    title_safe = html.escape(title or "Prenda Infantil OFFCORSS")

    sale_price = (
        int(round(price_regular * (1.0 - discount_pct / 100.0) / 10.0) * 10)
        if discount_pct > 0
        else price_regular
    )
    price_now_str = format_cop_price(sale_price)
    price_old_str = format_cop_price(price_regular)

    discount_badge_html = ""
    if discount_pct > 0:
        discount_badge_html = (
            f'<div style="position:absolute;top:14px;left:0;background:{OFFCORSS_BRAND["red_sale"]};'
            f'color:#FFFFFF;font-size:12px;font-weight:700;padding:3px 10px;'
            f'border-radius:0 8px 8px 0;letter-spacing:0.2px;z-index:3;">-{discount_pct}%</div>'
        )

    tag_html = ""
    if badge_tag.strip():
        tag_html = (
            f'<div style="position:absolute;top:14px;right:10px;background:{OFFCORSS_BRAND["tag_green"]};'
            f'color:#FFFFFF;font-size:10px;font-weight:700;padding:3px 8px;'
            f'border-radius:6px;letter-spacing:0.4px;text-transform:uppercase;z-index:3;">'
            f"{html.escape(badge_tag.strip())}</div>"
        )

    sizes_html = ""
    if show_sizes_bar and sizes:
        pills = []
        for idx, sz in enumerate(sizes[:6]):
            is_active = idx == 0
            bg = OFFCORSS_BRAND["black"] if is_active else "rgba(255,255,255,0.92)"
            fg = "#FFFFFF" if is_active else OFFCORSS_BRAND["dark_gray"]
            pills.append(
                f'<span style="background:{bg};color:{fg};font-size:10px;font-weight:600;'
                f'padding:3px 7px;border-radius:999px;line-height:1;">{html.escape(sz)}</span>'
            )
        sizes_html = (
            '<div style="position:absolute;left:10px;right:48px;bottom:10px;'
            'display:flex;flex-wrap:wrap;gap:4px;z-index:3;">'
            + "".join(pills)
            + "</div>"
        )

    quick_add_html = ""
    if show_quick_add:
        quick_add_html = (
            '<div title="Compra rápida" style="position:absolute;right:10px;bottom:10px;'
            "width:32px;height:32px;border-radius:50%;background:rgba(255,255,255,0.94);"
            f'color:{OFFCORSS_BRAND["muted_gray"]};display:flex;align-items:center;'
            'justify-content:center;font-size:20px;font-weight:400;line-height:1;'
            'box-shadow:0 2px 6px rgba(0,0,0,0.08);z-index:3;">+</div>'
        )

    if discount_pct > 0:
        price_html = (
            f'<span style="font-size:15px;font-weight:600;color:{OFFCORSS_BRAND["red_sale"]};">'
            f"{price_now_str}</span>"
            f'<span style="font-size:13px;font-weight:400;color:{OFFCORSS_BRAND["muted_gray"]};'
            f'text-decoration:line-through;">{price_old_str}</span>'
        )
    else:
        price_html = (
            f'<span style="font-size:15px;font-weight:600;color:{OFFCORSS_BRAND["dark_gray"]};">'
            f"{price_now_str}</span>"
        )

    outline_style = (
        f"outline:2px solid {OFFCORSS_BRAND['yellow']};outline-offset:6px;border-radius:10px;"
        if highlight
        else ""
    )

    return f"""
    <div style="
        font-family:'Plus Jakarta Sans','Segoe UI',sans-serif;
        width:100%;
        max-width:276px;
        margin:0 auto;
        background:transparent;
        {outline_style}
    ">
        <div style="
            position:relative;
            width:100%;
            aspect-ratio:2 / 3;
            background:{OFFCORSS_BRAND['card_bg']};
            border-radius:8px;
            overflow:hidden;
        ">
            <img src="{data_uri}" alt="{title_safe}" style="
                width:100%;
                height:100%;
                object-fit:cover;
                display:block;
            "/>
            {discount_badge_html}
            {tag_html}
            {sizes_html}
            {quick_add_html}
        </div>
        <div style="margin-top:8px;text-align:left;display:flex;flex-direction:column;gap:4px;">
            <div style="
                font-size:11px;
                font-weight:500;
                letter-spacing:0.5px;
                text-transform:uppercase;
                color:{OFFCORSS_BRAND['eyebrow_gray']};
                line-height:1.2;
            ">{eyebrow_safe}</div>
            <div title="{title_safe}" style="
                font-size:14px;
                font-weight:400;
                color:{OFFCORSS_BRAND['title_gray']};
                white-space:nowrap;
                overflow:hidden;
                text-overflow:ellipsis;
                line-height:1.35;
            ">{title_safe}</div>
            <div style="display:flex;align-items:baseline;gap:8px;margin-top:2px;">
                {price_html}
            </div>
        </div>
    </div>
    """


def _render_offcorss_storefront_chrome(active_category: str = "CATÁLOGO") -> None:
    """Cabecera visual inspirada en offcorss.com para contextualizar la vitrina."""
    cat_safe = html.escape(active_category.upper())
    st.markdown(
        f"""
        <div style="
            font-family:'Segoe UI',system-ui,-apple-system,Roboto,sans-serif;
            border:1px solid {OFFCORSS_BRAND['border_light']};
            border-radius:10px;
            overflow:hidden;
            margin-bottom:14px;
            background:#FFFFFF;
        ">
            <div style="
                background:{OFFCORSS_BRAND['tag_green']};
                color:#FFFFFF;
                text-align:center;
                font-size:11px;
                font-weight:600;
                letter-spacing:0.5px;
                padding:6px 12px;
            ">VISTA PREVIA EN VITRINA · ESTÁNDAR OFFCORSS.COM (CARD 2:3 · 800×1200 · #F1F1F3)</div>
            <div style="
                display:flex;
                align-items:center;
                justify-content:space-between;
                flex-wrap:wrap;
                gap:12px;
                padding:10px 16px;
                background:#FFFFFF;
            ">
                <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
                    <span style="
                        background:{OFFCORSS_BRAND['yellow']};
                        color:#000000;
                        font-weight:800;
                        font-size:15px;
                        letter-spacing:1px;
                        padding:3px 9px;
                        border-radius:6px;
                    ">OFFCORSS</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">BEBÉ</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">NIÑA</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">NIÑO</span>
                    <span style="font-size:12px;font-weight:700;color:#000000;border-bottom:2px solid {OFFCORSS_BRAND['yellow']};padding-bottom:2px;">{cat_safe}</span>
                </div>
                <span style="
                    background:{OFFCORSS_BRAND['yellow']};
                    color:#000000;
                    font-size:11px;
                    font-weight:700;
                    padding:4px 10px;
                    border-radius:999px;
                ">CATÁLOGO</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_batch_navigator(show_table: bool = True, key_prefix: str = "nav") -> int:
    """Checklist rápido y selector para revisar 1 o decenas de prendas (ej. lotes de 40)."""
    items: List[Dict[str, object]] = st.session_state["batch_items"]
    active_idx = max(0, min(int(st.session_state.get("active_item_idx", 0)), len(items) - 1))
    st.session_state["active_item_idx"] = active_idx

    if len(items) <= 1:
        return active_idx

    total = len(items)
    alerts_cnt = sum(1 for it in items if _has_alerts(it["output"]))  # type: ignore[arg-type]
    catalog_cnt = sum(1 for it in items if it["decision"] == "catalogo")
    human_cnt = sum(1 for it in items if it["decision"] == "revision_humana")

    with st.container(border=True):
        st.markdown(f"**Checklist rápido del lote ({total} prendas)**")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total", str(total))
        k2.metric("Con alertas", str(alerts_cnt))
        k3.metric("En catálogo", str(catalog_cnt))
        k4.metric("Revisión humana", str(human_cnt))

        filter_opt = st.segmented_control(
            "Filtrar lote",
            options=["Todas", "Con alertas", "Pendientes", "En catálogo", "Revisión humana"],
            default="Todas",
            label_visibility="collapsed",
            key=f"{key_prefix}_batch_filter",
        )
        if not filter_opt:
            filter_opt = "Todas"

        filtered_indices: List[int] = []
        for idx, it in enumerate(items):
            out: PipelineOutput = it["output"]  # type: ignore[assignment]
            dec: str = str(it["decision"])
            if filter_opt == "Con alertas" and not _has_alerts(out):
                continue
            if filter_opt == "Pendientes" and dec != "pendiente":
                continue
            if filter_opt == "En catálogo" and dec != "catalogo":
                continue
            if filter_opt == "Revisión humana" and dec != "revision_humana":
                continue
            filtered_indices.append(idx)

        if show_table:
            rows = []
            for idx in filtered_indices:
                it = items[idx]
                out = it["output"]  # type: ignore[assignment]
                n_err = _alert_count(out)
                rows.append(
                    {
                        "#": idx + 1,
                        "SKU": out.sku,
                        "Título": out.catalogo.nombre_comercial,
                        "Alertas": f"⚠️ {n_err}" if _has_alerts(out) else "✅ Sin alertas",
                        "Decisión": DECISION_LABELS.get(str(it["decision"]), "⏳ Pendiente"),
                        "Segmento": f"{out.metadata_enriquecida.genero_sugerido} · {out.metadata_enriquecida.rango_edad_sugerido}",
                    }
                )
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True, height=min(240, 42 + 35 * len(rows)))
            else:
                st.caption("No hay prendas en esta categoría del filtro.")

        select_pool = filtered_indices or list(range(total))
        if active_idx not in select_pool:
            active_idx = select_pool[0]
            st.session_state["active_item_idx"] = active_idx

        c_prev, c_sel, c_next = st.columns([0.85, 3.0, 0.85], vertical_alignment="bottom")
        pos_in_pool = select_pool.index(active_idx)
        with c_prev:
            if st.button(
                "← Anterior",
                disabled=(pos_in_pool <= 0),
                width="stretch",
                key=f"{key_prefix}_prev_item",
            ):
                _set_active_idx(select_pool[pos_in_pool - 1])
                st.rerun()
        with c_sel:
            chosen = st.selectbox(
                "Prenda activa",
                options=select_pool,
                index=pos_in_pool,
                format_func=lambda i: (
                    f"[{i + 1}/{total}] {items[i]['output'].sku} · "  # type: ignore[union-attr]
                    f"{'⚠️ ' if _has_alerts(items[i]['output']) else ''}"  # type: ignore[arg-type]
                    f"{items[i]['output'].catalogo.nombre_comercial} "  # type: ignore[union-attr]
                    f"({DECISION_LABELS.get(str(items[i]['decision']), 'Pendiente')})"
                ),
                key=f"{key_prefix}_select_item",
            )
            if chosen != active_idx:
                _set_active_idx(int(chosen))
                st.rerun()
        with c_next:
            if st.button(
                "Siguiente →",
                disabled=(pos_in_pool >= len(select_pool) - 1),
                width="stretch",
                key=f"{key_prefix}_next_item",
            ):
                _set_active_idx(select_pool[pos_in_pool + 1])
                st.rerun()

    return int(st.session_state["active_item_idx"])


def _render_step_upload(ollama_ok: bool, save_plot: bool) -> None:
    """Paso 1: Cargar 1 o varias fotografías y ejecutar extracción (+ ERP opcional)."""
    hw_profile = detect_hardware_profile()
    hw_rec = recommend_model_for_hardware(hw_profile)
    rec_installed = check_ollama_health(ollama_url=DEFAULT_OLLAMA_URL, model=hw_rec.base_model)
    resolved_model, resolved_fb = resolve_active_ollama_model(
        fallback_default=hw_rec.base_model if rec_installed else DEFAULT_MODEL,
        ollama_url=DEFAULT_OLLAMA_URL,
    )
    active_model = str(st.session_state.get("active_vlm_model") or resolved_model)
    active_fallback = resolved_fb or hw_rec.fallback_model

    with st.expander(
        f"⚙️ Auto-configuración por hardware ({hw_profile.ram_gb:.0f} GB RAM · {hw_profile.gpu_name} → `{hw_rec.base_model}`)",
        expanded=(not ollama_ok),
    ):
        st.caption(
            f"**Perfil:** `{hw_rec.tier}` · **Modelo recomendado:** `{hw_rec.base_model}` "
            f"(derivado `{hw_rec.derived_model}`, `num_ctx={hw_rec.num_ctx}`) · "
            f"**Latencia estimada:** {hw_rec.estimated_latency}"
        )
        st.caption(hw_rec.reason)
        if rec_installed:
            st.success(f"Modelo óptimo `{hw_rec.base_model}` ya disponible en Ollama.")
        else:
            st.warning(f"El modelo óptimo `{hw_rec.base_model}` aún no está instalado en Ollama.")
        if st.button(
            f"⚡ Instalar / actualizar modelo óptimo ({hw_rec.base_model})",
            key="btn_auto_install_hw_model",
        ):
            prog = st.progress(0.0, text=f"Configurando {hw_rec.base_model} en Ollama...")
            try:
                install_recommended_model(
                    ollama_url=DEFAULT_OLLAMA_URL,
                    progress_callback=lambda status, pct: prog.progress(
                        pct, text=f"{status} ({pct * 100:.0f}%)" if pct > 0 else status
                    ),
                )
                prog.progress(1.0, text="¡Modelo óptimo instalado y configurado!")
                st.session_state["active_vlm_model"] = hw_rec.derived_model
                st.toast(f"Modelo óptimo listo: {hw_rec.derived_model}", icon="⚡")
                st.rerun()
            except Exception as exc:
                st.error(f"No se pudo instalar el modelo recomendado: {exc}")

    with st.container(border=True):
        st.subheader("Paso 1 · Cargar fotografía(s) de prenda")
        st.caption(
            "Sube una o varias fotos de prenda (o elige muestras de `data/input/`). "
            "Puedes operar en modo solo foto o cargar un JSON de metadata ERP para auditar inconsistencias."
        )

        uploaded_files = st.file_uploader(
            "Selecciona o arrastra las fotos de prenda",
            type=["webp", "jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="Puedes subir desde 1 prenda hasta lotes grandes para revisión rápida.",
        )

        selected_samples: List[Path] = []
        sample_images = _list_sample_images()
        if not uploaded_files and sample_images:
            with st.expander("O elegir fotos de ejemplo en `data/input/`", expanded=False):
                selected_names = st.multiselect(
                    "Fotos de ejemplo disponibles",
                    options=[p.name for p in sample_images],
                    default=[],
                )
                by_name = {p.name: p for p in sample_images}
                selected_samples = [by_name[name] for name in selected_names]

        input_items: List[Tuple[str, bytes]] = []
        if uploaded_files:
            input_items = [(f.name, f.getvalue()) for f in uploaded_files]
        elif selected_samples:
            input_items = [(p.name, p.read_bytes()) for p in selected_samples]

        if not input_items:
            existing_items = st.session_state.get("batch_items", [])
            if existing_items:
                st.info(
                    f"Tienes **{len(existing_items)} prenda(s) analizada(s) y guardada(s)** en "
                    f"`{DEFAULT_STORE_DIR.as_posix()}`."
                )
                st.button(
                    f"Ver prendas guardadas ({len(existing_items)}) →",
                    type="primary",
                    width="stretch",
                    on_click=_set_step,
                    args=(STEP_REVIEW,),
                )
            else:
                st.info("Carga una o más fotografías para comenzar el análisis paso a paso.")
            return

        # Miniaturas compactas (máximo 4 para no alargar la página)
        preview_count = min(len(input_items), 4)
        thumb_cols = st.columns(preview_count)
        for col, (fname, fbytes) in zip(thumb_cols, input_items[:preview_count]):
            with col:
                st.image(fbytes, caption=fname, width="stretch")
        if len(input_items) > 4:
            st.caption(f"+ {len(input_items) - 4} foto(s) adicionales listas en el lote ({len(input_items)} en total).")

        if not ollama_ok:
            st.error("El motor local no está disponible en este momento. Verifica que Ollama esté encendido y el modelo instalado.")

        erp_by_filename: Dict[str, object] = {}
        with st.expander("Opciones avanzadas: auditoría ERP (.json) y 2.º pase de auto-verificación", expanded=False):
            erp_upload = st.file_uploader(
                "Cargar metadata ERP opcional (.json) para detectar inconsistencias imagen vs. ERP",
                type=["json"],
                key="erp_metadata_uploader",
                help="Formato compatible con `data/input/metadata_input_ejemplo.json`.",
            )
            if erp_upload is not None:
                try:
                    with tempfile.TemporaryDirectory() as tmp_erp_dir:
                        tmp_erp_path = Path(tmp_erp_dir) / "erp.json"
                        tmp_erp_path.write_bytes(erp_upload.getvalue())
                        for prod_meta in load_metadata(tmp_erp_path):
                            erp_by_filename[prod_meta.image_file.lower()] = prod_meta
                    st.success(f"Metadata ERP cargada para {len(erp_by_filename)} prenda(s).")
                except Exception as exc:
                    st.error(f"No se pudo leer el JSON ERP: {exc}")

            enable_auto_verify = st.checkbox(
                "Activar 2.º pase de auto-verificación VLM post-extracción (duplica el tiempo en CPU)",
                value=False,
                key="chk_auto_verify_vlm",
            )

        btn_label = (
            "🚀 Analizar prenda"
            if len(input_items) == 1
            else f"🚀 Analizar {len(input_items)} prendas"
        )
        analyze_clicked = st.button(
            btn_label,
            type="primary",
            disabled=not ollama_ok,
            width="stretch",
        )

        with st.expander("Ver lectura instantánea de color y calidad (opcional antes de analizar)", expanded=False):
            fname0, fbytes0 = input_items[0]
            suffix = Path(fname0).suffix.lower() or ".jpg"
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_img = Path(tmp_dir) / f"preview{suffix}"
                tmp_img.write_bytes(fbytes0)
                ing = ingest_image(tmp_img)
                analysis = analyze_color_clusters(ing.image)
                quality = analyze_image_quality(ing.image, original_size=ing.original_size, analysis=analysis)
            _render_palette_cards(analysis.color_info)
            st.caption(
                f"Calidad técnica: `{quality.nivel_calidad}` · Resolución `{quality.resolucion}` · "
                f"Aspecto `{quality.relacion_aspecto}` · Fondo uniforme: `{'Sí' if quality.fondo_uniforme else 'No'}`"
            )

        if analyze_clicked:
            processed_count = 0
            last_inserted_idx = 0
            progress = st.progress(0.0, text="Iniciando análisis visual y verificación automática...")
            try:
                for idx, (fname, fbytes) in enumerate(input_items, start=1):
                    progress.progress(
                        (idx - 1) / len(input_items),
                        text=f"[{idx}/{len(input_items)}] Analizando `{fname}` y revisando toda la metadata...",
                    )
                    suffix = Path(fname).suffix.lower() or ".jpg"
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        img_path = Path(tmp_dir) / fname
                        if img_path.suffix.lower() != suffix:
                            img_path = Path(tmp_dir) / f"upload{suffix}"
                        img_path.write_bytes(fbytes)

                        erp_meta = erp_by_filename.get(fname.lower())
                        output, plot_path = process_image(
                            image_path=img_path,
                            sku=erp_meta.sku if erp_meta is not None else None,
                            metadata=erp_meta,  # type: ignore[arg-type]
                            model=active_model,
                            ollama_url=DEFAULT_OLLAMA_URL,
                            save_plot=save_plot,
                            output_dir=OUTPUT_DIR if save_plot else None,
                            auto_verify_errors=bool(enable_auto_verify),
                            fallback_model=active_fallback,
                        )
                    saved_item = save_analyzed_item(
                        output=output,
                        image_bytes=fbytes,
                        plot_path=plot_path,
                        decision="pendiente",
                        decision_note="",
                        status_tag="",
                        original_output=output.model_copy(deep=True),
                        store_dir=DEFAULT_STORE_DIR,
                    )
                    last_inserted_idx = _upsert_session_item(saved_item)
                    processed_count += 1

                progress.progress(1.0, text="¡Análisis completado y guardado en disco!")
                st.session_state["active_item_idx"] = last_inserted_idx
                _set_step(STEP_REVIEW)
                st.toast(f"Análisis listo y guardado ({processed_count} prenda/s)", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Error durante el análisis: {exc}")


def _render_step_review(ollama_ok: bool) -> None:
    """Paso 2: Revisión automática de toda la metadata, retroalimentación y edición manual."""
    items: List[Dict[str, object]] = st.session_state.get("batch_items", [])
    if not items:
        st.info("Primero carga y analiza al menos una foto en el **Paso 1**.")
        st.button("← Ir a Paso 1 · Cargar fotos", on_click=_set_step, args=(STEP_UPLOAD,))
        return

    active_idx = _render_batch_navigator(show_table=True, key_prefix="rev")
    item = items[active_idx]
    result: PipelineOutput = item["output"]  # type: ignore[assignment]
    image_bytes: bytes = item["image_bytes"]  # type: ignore[assignment]
    plot_path: Optional[Path] = item["plot_path"]  # type: ignore[assignment]
    item_id = str(item["id"])
    edit_key = f"edit_mode_{item_id}"
    enr = result.metadata_enriquecida
    rev: Optional[AutoReviewReport] = result.revision_automatica

    # Encabezado compacto centrado de la prenda activa
    with st.container(border=True):
        c_img, c_info = st.columns([0.8, 2.2], gap="medium", vertical_alignment="center")
        with c_img:
            st.image(image_bytes, caption=result.sku, width="stretch")
        with c_info:
            status_suffix = f" · _{item['status_tag']}_" if item.get("status_tag") else ""
            rev_time_txt = (
                f" · Verificación: `{rev.tiempo_verificacion_seg:.1f} s`"
                if (rev is not None and rev.tiempo_verificacion_seg > 0)
                else ""
            )
            st.markdown(f"### {result.catalogo.nombre_comercial}")
            st.caption(
                f"SKU `{result.sku}` · Modelo: `{result.modelo_usado}` · "
                f"⏱️ Consulta: `{result.tiempo_inferencia_seg:.1f} s`{rev_time_txt} · "
                f"Decisión: **{DECISION_LABELS.get(str(item['decision']), '⏳ Pendiente')}**"
                f"{status_suffix}"
            )
            conf_ext = result.confianza_extraccion
            time_delta = (
                f"+{rev.tiempo_verificacion_seg:.0f}s rev."
                if (rev is not None and rev.tiempo_verificacion_seg > 0)
                else result.modelo_usado
            )
            if conf_ext is not None:
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Línea", enr.linea)
                k2.metric("Segmento", enr.genero_sugerido, enr.rango_edad_sugerido)
                k3.metric("Color principal", result.color_cv.nombre_aproximado, result.color_cv.hex)
                fb_delta = "Respaldo activado" if conf_ext.fallback_activado else conf_ext.nivel_confianza
                k4.metric("Confianza", f"{conf_ext.indice_confianza:.0%}", fb_delta)
                k5.metric("Tiempo consulta", f"{result.tiempo_inferencia_seg:.1f} s", time_delta)
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Línea", enr.linea)
                k2.metric("Segmento", enr.genero_sugerido, enr.rango_edad_sugerido)
                k3.metric("Color principal", result.color_cv.nombre_aproximado, result.color_cv.hex)
                k4.metric("Tiempo consulta", f"{result.tiempo_inferencia_seg:.1f} s", time_delta)

            clip_vis = result.clasificacion_visual
            if clip_vis is not None:
                st.caption(
                    f"👁️ **FashionCLIP ({clip_vis.tiempo_clasificacion_seg:.2f}s):** "
                    f"`{clip_vis.tipo_prenda_top}` ({clip_vis.confianza_prenda:.0%}) · "
                    f"Conjunto: `{'Sí' if clip_vis.es_conjunto else 'No'}` ({clip_vis.confianza_conjunto:.0%}) · "
                    f"Manga: `{clip_vis.tipo_manga}` ({clip_vis.confianza_manga:.0%}) · "
                    f"Toma: `{clip_vis.tipo_toma}` ({clip_vis.confianza_toma:.0%})"
                )

    # Sub-navegación limpia para ver cada sección sin hacer scroll largo
    n_alerts = _alert_count(result)
    sub_labels = {
        "review": f"🔍 Revisión y retroalimentación ({n_alerts})" if _has_alerts(result) else "✅ Revisión y retroalimentación",
        "metadata": "🏷️ Metadata enriquecida y ficha",
        "quality": "📷 Calidad de foto",
    }
    default_sub = "review" if _has_alerts(result) else "metadata"
    active_sub = st.segmented_control(
        "Sección de resultado",
        options=["review", "metadata", "quality"],
        default=default_sub,
        format_func=lambda k: sub_labels[k],
        label_visibility="collapsed",
        key=f"sub_view_{item_id}",
    )
    if not active_sub:
        active_sub = default_sub

    # --- SUB-VISTA 1: REVISIÓN AUTOMÁTICA Y RETROALIMENTACIÓN ---
    if active_sub == "review":
        with st.container(border=True):
            st.markdown("#### Revisión automática de toda la metadata")
            if rev is not None and (rev.requiere_revision or rev.errores_detectados):
                alert_fn = st.error if rev.nivel_alerta == "CRITICO" else st.warning
                alert_fn(
                    f"**Se ha detectado información posiblemente inconsistente antes de publicar**\n\n"
                    f"{rev.resumen_alerta}"
                )
                for err in rev.errores_detectados:
                    badge = _render_severity_badge(err.severidad)
                    st.markdown(
                        f"""
                        <div style="
                            padding:10px 12px;
                            margin-bottom:8px;
                            border-radius:8px;
                            border:1px solid rgba(128,128,128,0.26);
                            background:rgba(128,128,128,0.04);
                        ">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <strong>Campo: <code>{html.escape(err.campo)}</code></strong>
                                {badge}
                            </div>
                            <div style="font-size:0.88rem;margin-top:5px;">
                                <b>Valor actual:</b> {html.escape(err.valor_actual)}<br/>
                                <b>Cambio sugerido:</b> {html.escape(err.mejora_sugerida)}<br/>
                                <span style="opacity:0.85;">{html.escape(err.motivo)}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                a1, a2 = st.columns(2)
                with a1:
                    if st.button(
                        "✨ Aplicar cambios sugeridos",
                        type="primary",
                        width="stretch",
                        key=f"apply_sug_{item_id}",
                    ):
                        updated_out, applied = apply_suggested_corrections(result, rev.errores_detectados)
                        item["output"] = updated_out
                        item["status_tag"] = "Correcciones aplicadas"
                        item["last_diff"] = [
                            {"Campo": c["Campo"], "Antes": c["Antes"], "Después": c["Aplicado"]}
                            for c in applied
                        ]
                        _persist_item(item)
                        st.toast(f"Cambios aplicados ({len(applied)} campo/s)", icon="✨")
                        st.rerun()
                with a2:
                    if st.button(
                        "🔄 Volver a verificar toda la metadata",
                        disabled=not ollama_ok,
                        width="stretch",
                        key=f"recheck_err_{item_id}",
                    ):
                        _run_recheck_for_item(item)
            else:
                msg = (
                    rev.resumen_alerta
                    if rev is not None
                    else "Sin alertas pendientes sobre la metadata actual."
                )
                st.success(f"**Sin inconsistencias detectadas:** {msg}")
                if st.button(
                    "🔄 Volver a verificar toda la metadata",
                    disabled=not ollama_ok,
                    key=f"recheck_ok_{item_id}",
                ):
                    _run_recheck_for_item(item)

            st.divider()
            st.markdown("#### Retroalimentación / Enviar nuevo prompt")
            current_combined = VLMCombinedOutput(
                catalogo=result.catalogo,
                metadata_enriquecida=result.metadata_enriquecida,
                evaluacion_foto=result.evaluacion_foto or PhotoAssessment(),
            )
            suggested_notes: List[str] = []
            if rev is not None and rev.errores_detectados:
                suggested_notes.extend(
                    f"{e.campo}: cambiar '{e.valor_actual}' por '{e.mejora_sugerida}' ({e.motivo})"
                    for e in rev.errores_detectados
                )
            else:
                suggested_notes.extend(
                    _detect_output_quality_issues(current_combined, color_cv=result.color_cv)
                )

            feedback_txt = st.text_area(
                "Indica qué error encontraste o qué ajuste quieres aplicar",
                value=" | ".join(suggested_notes),
                placeholder="Ej: La prenda es de Niño (2-7 años), no de Bebé niño; ajusta también el estilo y el título.",
                key=f"fb_txt_{item_id}",
            )
            if st.button(
                "🎯 Enviar retroalimentación y regenerar ficha",
                disabled=(not ollama_ok or not feedback_txt.strip()),
                width="stretch",
                key=f"fb_send_{item_id}",
            ):
                with st.spinner("Aplicando retroalimentación y regenerando la ficha..."):
                    try:
                        suffix = Path(result.image_file).suffix.lower() or ".webp"
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            tmp_img = Path(tmp_dir) / f"ref{suffix}"
                            tmp_img.write_bytes(image_bytes)
                            ing_full = ingest_image(tmp_img)
                            ref_bundle = prepare_vlm_image_bundle(
                                ing_full.image,
                                max_size=DEFAULT_VLM_IMAGE_MAX_SIZE,
                                include_three_zone_subsamples=True,
                            )

                        refine_model = str(
                            st.session_state.get("active_vlm_model")
                            or result.modelo_usado
                            or DEFAULT_MODEL
                        )
                        refined_vlm = refine_vlm_with_error_feedback(
                            image_base64=ref_bundle.primary_base64,
                            color_cv=result.color_cv,
                            previous_output=current_combined,
                            error_feedback=feedback_txt.strip(),
                            metadata=None,
                            calidad_cv=result.calidad_cv,
                            model=refine_model,
                            ollama_url=DEFAULT_OLLAMA_URL,
                            subsample_collage_base64=ref_bundle.subsample_collage_base64,
                            zone_subsamples=ref_bundle.zones_info,
                        )
                        new_output = result.model_copy(
                            update={
                                "catalogo": refined_vlm.catalogo,
                                "metadata_enriquecida": refined_vlm.metadata_enriquecida,
                                "evaluacion_foto": refined_vlm.evaluacion_foto,
                                "revision_automatica": AutoReviewReport(
                                    requiere_revision=False,
                                    nivel_alerta="OK",
                                    resumen_alerta="Ficha regenerada con tu retroalimentación.",
                                    errores_detectados=[],
                                    modelo_usado=refined_vlm.modelo_usado,
                                    tiempo_verificacion_seg=0.0,
                                ),
                                "tiempo_inferencia_seg": refined_vlm.tiempo_inferencia_seg,
                            }
                        )
                        old_enr = result.metadata_enriquecida
                        new_enr = refined_vlm.metadata_enriquecida
                        diffs = []
                        for label, before, after in [
                            ("Nombre comercial", result.catalogo.nombre_comercial, refined_vlm.catalogo.nombre_comercial),
                            ("Tipo de prenda", old_enr.tipo_prenda, new_enr.tipo_prenda),
                            ("Línea", old_enr.linea, new_enr.linea),
                            ("Género", old_enr.genero_sugerido, new_enr.genero_sugerido),
                            ("Rango edad", old_enr.rango_edad_sugerido, new_enr.rango_edad_sugerido),
                            ("Manga", old_enr.tipo_manga, new_enr.tipo_manga),
                            ("Estilo", old_enr.estilo, new_enr.estilo),
                            ("Color dominante", old_enr.color_dominante, new_enr.color_dominante),
                        ]:
                            if before != after:
                                diffs.append({"Campo": label, "Antes": before, "Después": after})

                        item["output"] = new_output
                        item["status_tag"] = "Refinado por retroalimentación"
                        item["last_diff"] = diffs
                        _persist_item(item)
                        st.toast("Ficha actualizada con éxito", icon="🎯")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"No se pudo regenerar la ficha: {exc}")

            last_diff = item.get("last_diff") or []
            if last_diff:
                st.success(f"Cambios recientes ({len(last_diff)} campo/s actualizado/s):")
                st.dataframe(last_diff, width="stretch", hide_index=True)

    # --- SUB-VISTA 2: METADATA ENRIQUECIDA + EDITAR INFORMACIÓN + FICHA ---
    elif active_sub == "metadata":
        with st.container(border=True):
            is_editing = bool(st.session_state.get(edit_key, False))
            h1, h2, h3 = st.columns([2.2, 1.2, 0.9], vertical_alignment="center")
            with h1:
                st.markdown("#### Metadata enriquecida y ficha comercial")
            with h2:
                if not is_editing:
                    if st.button(
                        "✏️ Editar información",
                        type="secondary",
                        width="stretch",
                        key=f"btn_edit_{item_id}",
                    ):
                        st.session_state[edit_key] = True
                        st.rerun()
                else:
                    if st.button(
                        "✖️ Cancelar edición",
                        width="stretch",
                        key=f"btn_cancel_{item_id}",
                    ):
                        st.session_state[edit_key] = False
                        st.rerun()
            with h3:
                if item.get("status_tag") and not is_editing:
                    if st.button(
                        "↩️ Restaurar",
                        width="stretch",
                        key=f"btn_restore_{item_id}",
                    ):
                        orig: PipelineOutput = item["original_output"]  # type: ignore[assignment]
                        item["output"] = orig.model_copy(deep=True)
                        item["status_tag"] = ""
                        item["last_diff"] = []
                        _persist_item(item)
                        st.toast("Valores originales restaurados", icon="↩️")
                        st.rerun()

            if is_editing:
                lineas_opts = list(get_args(LineaCatalogo))
                generos_opts = list(get_args(GeneroCatalogo))
                edades_opts = list(get_args(RangoEdadCatalogo))
                mangas_opts = list(get_args(TipoManga))

                with st.form(key=f"form_edit_{item_id}"):
                    ed_title = st.text_input("Nombre comercial", value=result.catalogo.nombre_comercial)
                    ed_desc = st.text_area("Descripción corta", value=result.catalogo.descripcion_corta, height=78)
                    ed_seo = st.text_input(
                        "Palabras clave SEO (separadas por coma)",
                        value=", ".join(result.catalogo.palabras_clave_seo),
                    )
                    st.divider()
                    ef1, ef2 = st.columns(2, gap="medium")
                    with ef1:
                        ed_tipo = st.text_input("Tipo de prenda", value=enr.tipo_prenda)
                        ed_linea = st.selectbox(
                            "Línea de catálogo",
                            options=lineas_opts,
                            index=lineas_opts.index(enr.linea) if enr.linea in lineas_opts else 0,
                        )
                        ed_conj = st.checkbox("¿Es conjunto (2 o más piezas)?", value=enr.es_conjunto)
                        ed_piezas = st.text_input(
                            "Piezas detectadas (coma)",
                            value=", ".join(enr.piezas_detectadas),
                        )
                        ed_genero = st.selectbox(
                            "Género sugerido",
                            options=generos_opts,
                            index=generos_opts.index(enr.genero_sugerido) if enr.genero_sugerido in generos_opts else 0,
                        )
                        ed_edad = st.selectbox(
                            "Rango de edad sugerido",
                            options=edades_opts,
                            index=edades_opts.index(enr.rango_edad_sugerido) if enr.rango_edad_sugerido in edades_opts else 0,
                        )
                        ed_estilo = st.text_input("Estilo", value=enr.estilo)
                        ed_ocasion = st.text_input("Ocasión de uso", value=enr.ocasion_de_uso)
                        ed_temporada = st.text_input("Temporada", value=enr.temporada)
                    with ef2:
                        ed_manga = st.selectbox(
                            "Tipo de manga",
                            options=mangas_opts,
                            index=mangas_opts.index(enr.tipo_manga) if enr.tipo_manga in mangas_opts else 0,
                        )
                        ed_cuello = st.text_input("Tipo de cuello", value=enr.tipo_cuello)
                        ed_fit = st.text_input("Silueta / Fit", value=enr.silueta_fit)
                        ed_patron = st.text_input("Estampado / Patrón", value=enr.estampado_patron)
                        ed_color_dom = st.text_input("Color dominante", value=enr.color_dominante)
                        ed_colores_sec = st.text_input(
                            "Colores secundarios (coma)",
                            value=", ".join(enr.colores_secundarios),
                        )
                        ed_detalles = st.text_input(
                            "Detalles visibles (coma)",
                            value=", ".join(enr.detalles_visibles),
                        )
                        ed_comb = st.text_area(
                            "Sugerencia de combinación",
                            value=enr.sugerencia_combinacion,
                            height=84,
                        )

                    saved = st.form_submit_button("💾 Guardar cambios", type="primary", width="stretch")

                if saved:
                    split_csv = lambda s: [x.strip() for x in s.split(",") if x.strip()]
                    updated_enr = EnrichedMetadata(
                        tipo_prenda=ed_tipo.strip() or enr.tipo_prenda,
                        linea=ed_linea,
                        es_conjunto=bool(ed_conj),
                        piezas_detectadas=split_csv(ed_piezas) or [ed_tipo.strip() or enr.tipo_prenda],
                        genero_sugerido=ed_genero,
                        rango_edad_sugerido=ed_edad,
                        tipo_manga=ed_manga,
                        tipo_cuello=ed_cuello.strip() or "no aplica",
                        silueta_fit=ed_fit.strip() or "regular",
                        estampado_patron=ed_patron.strip() or "liso",
                        detalles_visibles=split_csv(ed_detalles),
                        estilo=ed_estilo.strip() or enr.estilo,
                        ocasion_de_uso=ed_ocasion.strip() or enr.ocasion_de_uso,
                        temporada=ed_temporada.strip() or enr.temporada,
                        color_dominante=ed_color_dom.strip() or enr.color_dominante,
                        colores_secundarios=split_csv(ed_colores_sec),
                        sugerencia_combinacion=ed_comb.strip() or enr.sugerencia_combinacion,
                        confianza_modelo=enr.confianza_modelo,
                    )
                    updated_cat = result.catalogo.model_copy(
                        update={
                            "nombre_comercial": ed_title.strip() or result.catalogo.nombre_comercial,
                            "descripcion_corta": ed_desc.strip() or result.catalogo.descripcion_corta,
                            "palabras_clave_seo": split_csv(ed_seo) or result.catalogo.palabras_clave_seo,
                        }
                    )
                    cleared_review = AutoReviewReport(
                        requiere_revision=False,
                        nivel_alerta="OK",
                        resumen_alerta="Ficha validada y editada manualmente por el analista.",
                        errores_detectados=[],
                        modelo_usado=result.modelo_usado,
                        tiempo_verificacion_seg=0.0,
                    )
                    item["output"] = result.model_copy(
                        update={
                            "catalogo": updated_cat,
                            "metadata_enriquecida": updated_enr,
                            "revision_automatica": cleared_review,
                        }
                    )
                    item["status_tag"] = "Editado manualmente"
                    _persist_item(item)
                    st.session_state[edit_key] = False
                    st.toast("Información actualizada", icon="✅")
                    st.rerun()
            else:
                st.write(result.catalogo.descripcion_corta)
                if result.catalogo.bullets:
                    for b in result.catalogo.bullets:
                        st.markdown(f"- {b}")

                st.markdown("**Atributos destacados:**")
                _render_chips(result.catalogo.atributos_destacados, bg="rgba(25,118,210,0.12)")
                st.markdown("**Palabras clave SEO:**")
                _render_chips(result.catalogo.palabras_clave_seo, bg="rgba(46,125,50,0.12)")

                st.divider()
                c_a, c_b = st.columns(2, gap="medium")
                with c_a:
                    st.markdown("**Clasificación**")
                    st.table(
                        {
                            "Atributo": [
                                "Tipo de prenda",
                                "Línea",
                                "¿Es conjunto?",
                                "Piezas",
                                "Género",
                                "Rango de edad",
                                "Estilo",
                                "Ocasión",
                                "Temporada",
                            ],
                            "Valor": [
                                enr.tipo_prenda,
                                enr.linea,
                                "Sí" if enr.es_conjunto else "No",
                                ", ".join(enr.piezas_detectadas) or "—",
                                enr.genero_sugerido,
                                enr.rango_edad_sugerido,
                                enr.estilo,
                                enr.ocasion_de_uso,
                                enr.temporada,
                            ],
                        }
                    )
                with c_b:
                    st.markdown("**Diseño y color**")
                    st.table(
                        {
                            "Atributo": [
                                "Manga",
                                "Cuello",
                                "Silueta / Fit",
                                "Estampado",
                                "Color dominante",
                                "Secundarios",
                                "Detalles visibles",
                                "Combinación",
                            ],
                            "Valor": [
                                enr.tipo_manga,
                                enr.tipo_cuello,
                                enr.silueta_fit,
                                enr.estampado_patron,
                                enr.color_dominante,
                                ", ".join(enr.colores_secundarios) or "—",
                                ", ".join(enr.detalles_visibles) or "—",
                                enr.sugerencia_combinacion,
                            ],
                        }
                    )

                with st.expander("Ver paleta cromática real extraída de la foto", expanded=False):
                    _render_palette_cards(result.color_cv)

    # --- SUB-VISTA 3: CALIDAD DE IMAGEN ---
    else:
        with st.container(border=True):
            q1, q2 = st.columns(2, gap="medium")
            with q1:
                st.markdown("**Métricas técnicas de la foto**")
                if result.calidad_cv is not None:
                    q = result.calidad_cv
                    st.table(
                        {
                            "Métrica": [
                                "Calidad general",
                                "Resolución",
                                "Proporción",
                                "Nitidez",
                                "Brillo promedio",
                                "Fondo uniforme",
                                "Ocupación prenda",
                            ],
                            "Valor": [
                                q.nivel_calidad,
                                q.resolucion,
                                q.relacion_aspecto,
                                str(q.nitidez_score),
                                f"{q.brillo_promedio:.1f}%",
                                "Sí" if q.fondo_uniforme else "No",
                                f"{q.ocupacion_prenda_pct:.1f}%",
                            ],
                        }
                    )
                    for obs in q.observaciones:
                        st.markdown(f"- {obs}")
                else:
                    st.caption("Sin métricas técnicas disponibles.")
            with q2:
                st.markdown("**Evaluación visual e-commerce**")
                if result.evaluacion_foto is not None:
                    ev = result.evaluacion_foto
                    st.table(
                        {
                            "Aspecto": ["Tipo de toma", "Encuadre", "Fondo limpio", "Apta e-commerce"],
                            "Valor": [
                                ev.tipo_toma,
                                ev.encuadre,
                                "Sí" if ev.fondo_limpio else "No",
                                ev.calidad_ecommerce,
                            ],
                        }
                    )
                    for obs in ev.observaciones:
                        st.markdown(f"- {obs}")
                else:
                    st.caption("Sin evaluación visual disponible.")

            resolved_plot = plot_path or (OUTPUT_DIR / f"clusters_{result.sku.lower()}.png")
            if resolved_plot.is_file():
                with st.expander("Ver gráfico de distribución de color", expanded=False):
                    st.image(str(resolved_plot), width="stretch")

    # Barra de navegación paso a paso
    nav_l, nav_r = st.columns(2)
    with nav_l:
        st.button("← Paso 1 · Cargar fotos", width="stretch", on_click=_set_step, args=(STEP_UPLOAD,))
    with nav_r:
        st.button(
            "Siguiente · Vista E-Commerce →",
            type="primary",
            width="stretch",
            on_click=_set_step,
            args=(STEP_ECOM,),
        )


def _run_recheck_for_item(item: Dict[str, object]) -> None:
    """Re-ejecuta el verificador automático sobre toda la metadata del ítem activo."""
    result: PipelineOutput = item["output"]  # type: ignore[assignment]
    image_bytes: bytes = item["image_bytes"]  # type: ignore[assignment]
    with st.spinner("Revisando toda la metadata contra la fotografía..."):
        try:
            suffix = Path(result.image_file).suffix.lower() or ".webp"
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_img = Path(tmp_dir) / f"chk{suffix}"
                tmp_img.write_bytes(image_bytes)
                ing_full = ingest_image(tmp_img)
                recheck_bundle = prepare_vlm_image_bundle(
                    ing_full.image,
                    max_size=DEFAULT_VLM_IMAGE_MAX_SIZE,
                    include_three_zone_subsamples=False,
                )

            recheck_model = str(
                st.session_state.get("active_vlm_model")
                or result.modelo_usado
                or DEFAULT_MODEL
            )
            new_rev = run_automatic_error_checker(
                image_base64=recheck_bundle.primary_base64,
                color_cv=result.color_cv,
                catalogo=result.catalogo,
                enriched=result.metadata_enriquecida,
                model=recheck_model,
                ollama_url=DEFAULT_OLLAMA_URL,
            )
            item["output"] = result.model_copy(update={"revision_automatica": new_rev})
            _persist_item(item)
            st.toast("Revisión completada", icon="🔍")
            st.rerun()
        except Exception as exc:
            st.error(f"No se pudo completar la revisión: {exc}")


def _render_step_ecommerce() -> None:
    """Paso 3: Vista E-Commerce y Vitrina offcorss.com (strictly AFTER inference)."""
    items: List[Dict[str, object]] = st.session_state.get("batch_items", [])
    if not items:
        st.info(
            "La vista e-commerce y vitrina se habilita después de analizar la prenda. "
            "Carga una foto en el **Paso 1**."
        )
        st.button("← Ir a Paso 1 · Cargar fotos", on_click=_set_step, args=(STEP_UPLOAD,))
        return

    active_idx = _render_batch_navigator(show_table=False, key_prefix="ecom")
    item = items[active_idx]
    result: PipelineOutput = item["output"]  # type: ignore[assignment]
    image_bytes: bytes = item["image_bytes"]  # type: ignore[assignment]
    item_id = str(item["id"])
    enr = result.metadata_enriquecida

    ecom_tab_labels = {
        "card": "🖼️ Card ajustada y descarga",
        "shelf": "🏬 Vista en vitrina offcorss.com",
        "risks": "🛡️ Variaciones controladas, riesgos y límites",
    }
    view_mode = st.segmented_control(
        "Modo e-commerce",
        options=["card", "shelf", "risks"],
        default="card",
        format_func=lambda k: ecom_tab_labels[k],
        label_visibility="collapsed",
        key=f"ecom_mode_{item_id}",
    )
    if not view_mode:
        view_mode = "card"

    # Leer/mostrar controles de ajuste (se preservan entre Card y Vitrina)
    preset_keys: List[PresetKey] = ["card_standard", "pdp_hd", "square_catalog"]
    key_prefix = f"ecom_{item_id}"

    if view_mode == "card":
        with st.container(border=True):
            ctrl_col, prev_col = st.columns([1.05, 1.25], gap="large")
            with ctrl_col:
                st.markdown("#### Ajuste para `offcorss.com`")
                preset_key: PresetKey = st.selectbox(
                    "Formato de imagen",
                    options=preset_keys,
                    format_func=lambda k: OFFCORSS_PRESETS[k].label,
                    key=f"{key_prefix}_preset",
                )
                fit_label = st.segmented_control(
                    "Encuadre",
                    options=["Completo (contain)", "Llenar card (cover)"],
                    default="Completo (contain)",
                    key=f"{key_prefix}_fit",
                )
                fit_mode: FitMode = "cover" if (fit_label and "cover" in fit_label) else "contain"

                bg_mode: BgMode = "auto"
                margin_pct = 4.0
                focal_y = 0.45
                if fit_mode == "contain":
                    bg_options: Dict[str, BgMode] = {
                        "Auto (muestreado de la foto)": "auto",
                        "Gris estudio offcorss.com (#F1F1F3)": "offcorss_gray",
                        "Blanco puro (#FFFFFF)": "pure_white",
                        "Editorial suave (paleta real)": "editorial_tint",
                    }
                    bg_sel = st.selectbox(
                        "Fondo de relleno",
                        options=list(bg_options.keys()),
                        key=f"{key_prefix}_bg",
                    )
                    bg_mode = bg_options[bg_sel]
                    margin_pct = float(
                        st.slider("Margen interior (%)", min_value=0, max_value=14, value=4, key=f"{key_prefix}_margin")
                    )
                else:
                    focal_y = float(
                        st.slider(
                            "Punto focal vertical",
                            min_value=0.0,
                            max_value=1.0,
                            value=0.45,
                            step=0.05,
                            key=f"{key_prefix}_focal",
                        )
                    )

                c_fmt, c_q = st.columns(2)
                with c_fmt:
                    export_fmt: ExportFormat = st.selectbox(
                        "Archivo",
                        options=["WEBP", "JPEG", "PNG"],
                        index=0,
                        key=f"{key_prefix}_fmt",
                    )
                with c_q:
                    quality_val = st.slider(
                        "Calidad",
                        min_value=70,
                        max_value=96,
                        value=88,
                        disabled=(export_fmt == "PNG"),
                        key=f"{key_prefix}_qual",
                    )

                with st.expander("Ajustar texto, precio y tallas en la card", expanded=False):
                    eyebrow = st.text_input("Etiqueta superior", value=enr.linea, key=f"{key_prefix}_eyebrow")
                    card_title = st.text_input(
                        "Título en card",
                        value=result.catalogo.nombre_comercial,
                        key=f"{key_prefix}_title",
                    )
                    p1, p2 = st.columns(2)
                    with p1:
                        price_regular = int(
                            st.number_input(
                                "Precio (COP)",
                                min_value=9900,
                                max_value=999900,
                                value=79990,
                                step=1000,
                                key=f"{key_prefix}_price",
                            )
                        )
                    with p2:
                        discount_pct = int(
                            st.slider("Descuento %", min_value=0, max_value=70, value=0, step=5, key=f"{key_prefix}_disc")
                        )
                    show_sizes_bar = st.checkbox("Mostrar barra de tallas", value=True, key=f"{key_prefix}_sz")
                    badge_tag = st.text_input("Etiqueta opcional (ej. NUEVO)", value="", key=f"{key_prefix}_tag")

            accent_rgb = (
                (int(result.color_cv.rgb[0]), int(result.color_cv.rgb[1]), int(result.color_cv.rgb[2]))
                if len(result.color_cv.rgb) >= 3
                else None
            )
            asset: FormattedAsset = format_image_for_offcorss(
                image_source=image_bytes,
                sku=result.sku,
                preset_key=preset_key,
                fit_mode=fit_mode,
                bg_mode=bg_mode,
                margin_pct=margin_pct,
                focal_y=focal_y,
                output_format=export_fmt,
                quality=quality_val,
                accent_rgb=accent_rgb,
            )
            sizes = estimate_sizes_for_age(enr.rango_edad_sugerido)

            with prev_col:
                st.markdown("#### Vista previa `offcorss.com`")
                card_html = _build_offcorss_card_html(
                    data_uri=asset.data_uri,
                    eyebrow=eyebrow,
                    title=card_title,
                    price_regular=price_regular,
                    discount_pct=discount_pct,
                    sizes=sizes,
                    show_sizes_bar=show_sizes_bar,
                    show_quick_add=True,
                    badge_tag=badge_tag,
                )
                st.markdown(
                    f'<div style="background:#FFFFFF;padding:18px 14px;border-radius:12px;'
                    f'border:1px solid {OFFCORSS_BRAND["border_light"]};">{card_html}</div>',
                    unsafe_allow_html=True,
                )
                st.space("small")
                k1, k2, k3 = st.columns(3)
                k1.metric("Tamaño", f"{asset.preset.width}×{asset.preset.height}")
                k2.metric("Relación", asset.preset.aspect_label)
                k3.metric("Peso", f"{asset.size_kb:.1f} KB")

                mime_map = {"WEBP": "image/webp", "JPEG": "image/jpeg", "PNG": "image/png"}
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        label=f"⬇️ Imagen ({export_fmt})",
                        data=asset.data,
                        file_name=asset.filename,
                        mime=mime_map[export_fmt],
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_dl_img",
                    )
                with d2:
                    zip_bytes, zip_name = build_ecommerce_zip_bundle(
                        image_source=image_bytes,
                        sku=result.sku,
                        fit_mode=fit_mode,
                        bg_mode=bg_mode,
                        margin_pct=margin_pct,
                        focal_y=focal_y,
                        pipeline_output=result,
                    )
                    st.download_button(
                        label="📦 Pack completo (.zip)",
                        data=zip_bytes,
                        file_name=zip_name,
                        mime="application/zip",
                        width="stretch",
                        help="Incluye imagen 800×1200, HD 1600×2400 y ficha estructurada JSON/CSV.",
                        key=f"{key_prefix}_dl_zip",
                    )
    elif view_mode == "risks":
        # Función 4: Validación visual controlada + evaluación automática de riesgos y límites del modelo de imagen
        risk_report = evaluate_visual_model_risks(result)
        dom_rgb = (
            (int(result.color_cv.rgb[0]), int(result.color_cv.rgb[1]), int(result.color_cv.rgb[2]))
            if len(result.color_cv.rgb) >= 3
            else None
        )

        with st.container(border=True):
            st.markdown("#### 🛡️ Política creativa controlada y límites del modelo de imagen")
            policy_label_map = {
                "BLOQUEADO_IA_GENERATIVA": "🚫 IA generativa BLOQUEADA (foto con menor / solo edición determinista)",
                "SOLO_EDICION_DETERMINISTA": "⚠️ Solo edición determinista (estampado / color sensible)",
                "VARIACION_FONDO_CONTROLADA": "✅ Apta para variación controlada de fondo (máscara intacta)",
            }
            policy_title = policy_label_map[risk_report.politica_creativa]
            if risk_report.politica_creativa == "BLOQUEADO_IA_GENERATIVA":
                st.error(f"**{policy_title}**\n\n{risk_report.resumen_politica}")
            elif risk_report.politica_creativa == "SOLO_EDICION_DETERMINISTA":
                st.warning(f"**{policy_title}**\n\n{risk_report.resumen_politica}")
            else:
                st.success(f"**{policy_title}**\n\n{risk_report.resumen_politica}")

            p_col, b_col = st.columns(2, gap="medium")
            with p_col:
                st.markdown("**✅ Permitido en el flujo**")
                for ok_rule in risk_report.permitido:
                    st.markdown(f"- {ok_rule}")
            with b_col:
                st.markdown("**⛔ Bloqueado por política de catálogo**")
                for blk_rule in risk_report.bloqueado:
                    st.markdown(f"- {blk_rule}")

        with st.container(border=True):
            st.markdown("#### 🎨 3 variaciones visuales controladas (0% alteración de la prenda)")
            st.caption(
                "Transformaciones 100% deterministas en CPU (<0.3 s): preservan intactos costuras, "
                "estampados, tipografía y color RGB real de la prenda."
            )
            variations = generate_controlled_visual_variations(
                image_source=image_bytes,
                sku=result.sku,
                dominant_rgb=dom_rgb,
            )
            v_cols = st.columns(len(variations), gap="medium")
            for idx_v, (v_title, v_desc, v_asset) in enumerate(variations):
                with v_cols[idx_v]:
                    st.image(v_asset.data, caption=f"{v_title} · {v_asset.bg_hex}", width="stretch")
                    st.caption(f"{v_desc} (`{v_asset.preset.width}×{v_asset.preset.height}`, `{v_asset.size_kb:.1f} KB`)")
                    st.download_button(
                        label=f"⬇️ Descargar WebP",
                        data=v_asset.data,
                        file_name=v_asset.filename,
                        mime="image/webp",
                        width="stretch",
                        key=f"{key_prefix}_var_{idx_v}",
                    )

        with st.container(border=True):
            st.markdown("#### ⚠️ Riesgos detectados y límites reales del modelo de imagen")
            sev_badge_map = {"ALTO": "🔴 ALTO", "MEDIO": "🟠 MEDIO", "BAJO": "🟢 BAJO"}
            for risk in risk_report.riesgos_detectados:
                st.markdown(
                    f"""
                    <div style="
                        padding:10px 12px;
                        margin-bottom:8px;
                        border-radius:8px;
                        border:1px solid rgba(128,128,128,0.26);
                        background:rgba(128,128,128,0.04);
                    ">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong>{html.escape(risk.categoria)}</strong>
                            <span style="font-size:0.82rem;font-weight:700;">{sev_badge_map.get(risk.nivel, risk.nivel)}</span>
                        </div>
                        <div style="font-size:0.88rem;margin-top:5px;">
                            <b>Riesgo:</b> {html.escape(risk.riesgo)}<br/>
                            <b>Límite del modelo:</b> {html.escape(risk.limite_modelo)}<br/>
                            <b>Mitigación aplicada:</b> {html.escape(risk.mitigacion)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("📌 Límites estructurales de los modelos de visión (CV + FashionCLIP + VLM)", expanded=True):
                for lim in risk_report.limites_modelo_vision:
                    st.markdown(f"- {lim}")
    else:
        # Vista en vitrina offcorss.com (3 columnas, estrictamente después de la inferencia)
        with st.container(border=True):
            eyebrow_val = str(st.session_state.get(f"{key_prefix}_eyebrow", enr.linea))
            title_val = str(st.session_state.get(f"{key_prefix}_title", result.catalogo.nombre_comercial))
            price_val = int(st.session_state.get(f"{key_prefix}_price", 79990))
            disc_val = int(st.session_state.get(f"{key_prefix}_disc", 0))
            badge_val = str(st.session_state.get(f"{key_prefix}_tag", ""))
            sizes_val = estimate_sizes_for_age(enr.rango_edad_sugerido)

            main_asset = format_image_for_offcorss(
                image_source=image_bytes,
                sku=result.sku,
                preset_key="card_standard",
                fit_mode="contain",
                bg_mode="auto",
                margin_pct=4.0,
                output_format="WEBP",
            )
            _render_offcorss_storefront_chrome(active_category=eyebrow_val or "CATÁLOGO")

            shelf_cards: List[str] = [
                _build_offcorss_card_html(
                    data_uri=main_asset.data_uri,
                    eyebrow=eyebrow_val,
                    title=title_val,
                    price_regular=price_val,
                    discount_pct=disc_val,
                    sizes=sizes_val,
                    show_sizes_bar=True,
                    show_quick_add=True,
                    badge_tag=badge_val or "ACTUAL",
                    highlight=True,
                )
            ]

            # Completar vitrina primero con otras prendas del lote analizado
            for other_idx, other_item in enumerate(items):
                if len(shelf_cards) >= 3:
                    break
                if other_idx == active_idx:
                    continue
                other_out: PipelineOutput = other_item["output"]  # type: ignore[assignment]
                other_bytes: bytes = other_item["image_bytes"]  # type: ignore[assignment]
                other_asset = format_image_for_offcorss(
                    image_source=other_bytes,
                    sku=other_out.sku,
                    preset_key="card_standard",
                    fit_mode="contain",
                    bg_mode="auto",
                    margin_pct=4.0,
                    output_format="WEBP",
                )
                shelf_cards.append(
                    _build_offcorss_card_html(
                        data_uri=other_asset.data_uri,
                        eyebrow=other_out.metadata_enriquecida.linea,
                        title=other_out.catalogo.nombre_comercial,
                        price_regular=89990 if len(shelf_cards) == 1 else 69990,
                        discount_pct=0,
                        sizes=estimate_sizes_for_age(other_out.metadata_enriquecida.rango_edad_sugerido),
                        show_sizes_bar=False,
                        show_quick_add=True,
                    )
                )

            # Si solo hay 1 prenda en el lote, rellenar con muestras locales para contexto visual
            for sample_path in _list_sample_images():
                if len(shelf_cards) >= 3:
                    break
                if build_sku_from_filename(sample_path).lower() == result.sku.lower():
                    continue
                sample_asset = format_image_for_offcorss(
                    image_source=sample_path,
                    sku=build_sku_from_filename(sample_path),
                    preset_key="card_standard",
                    fit_mode="contain",
                    bg_mode="auto",
                    margin_pct=4.0,
                    output_format="WEBP",
                )
                shelf_cards.append(
                    _build_offcorss_card_html(
                        data_uri=sample_asset.data_uri,
                        eyebrow="MODA",
                        title=sample_path.stem.replace("-", " ").title(),
                        price_regular=89990 if len(shelf_cards) == 1 else 69990,
                        discount_pct=20 if len(shelf_cards) == 1 else 0,
                        sizes=["2T", "3T", "4T", "5T", "6"],
                        show_sizes_bar=False,
                        show_quick_add=True,
                    )
                )

            st.markdown(
                f'<div style="background:#FFFFFF;padding:20px 14px;border-radius:12px;'
                f'border:1px solid {OFFCORSS_BRAND["border_light"]};'
                f'display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:18px;">'
                + "".join(shelf_cards)
                + "</div>",
                unsafe_allow_html=True,
            )

    nav_l, nav_r = st.columns(2)
    with nav_l:
        st.button("← Paso 2 · Metadata y revisión", width="stretch", on_click=_set_step, args=(STEP_REVIEW,))
    with nav_r:
        st.button(
            "Siguiente · Decisión y catálogo →",
            type="primary",
            width="stretch",
            on_click=_set_step,
            args=(STEP_DECISION,),
        )


def _render_step_decision() -> None:
    """Paso 4: Acción final (Agregar al catálogo / Mandar a revisión humana) y salida lista para integración."""
    items: List[Dict[str, object]] = st.session_state.get("batch_items", [])
    if not items:
        st.info("Aún no hay prendas analizadas. Empieza en el **Paso 1**.")
        st.button("← Ir a Paso 1 · Cargar fotos", on_click=_set_step, args=(STEP_UPLOAD,))
        return

    active_idx = _render_batch_navigator(show_table=False, key_prefix="dec")
    item = items[active_idx]
    result: PipelineOutput = item["output"]  # type: ignore[assignment]
    image_bytes: bytes = item["image_bytes"]  # type: ignore[assignment]
    item_id = str(item["id"])
    enr = result.metadata_enriquecida

    with st.container(border=True):
        st.subheader("Paso 4 · Decisión final para esta prenda")
        c_img, c_sum = st.columns([0.85, 2.15], gap="medium", vertical_alignment="center")
        with c_img:
            st.image(image_bytes, caption=result.sku, width="stretch")
        with c_sum:
            st.markdown(f"**{result.catalogo.nombre_comercial}**")
            st.caption(
                f"Línea: `{enr.linea}` · Segmento: `{enr.genero_sugerido} ({enr.rango_edad_sugerido})` · "
                f"Color: `{enr.color_dominante}`"
            )
            if _has_alerts(result):
                st.warning(
                    f"Esta prenda todavía tiene **{_alert_count(result)} posible(s) inconsistencia(s)** "
                    "detectada(s). Puedes corregirla en el Paso 2 o enviarla a revisión humana."
                )
            else:
                st.success("Metadata verificada y lista para integrar al catálogo.")

            st.markdown(
                f"**Estado actual:** {DECISION_LABELS.get(str(item['decision']), '⏳ Pendiente')}"
            )

        note_val = st.text_input(
            "Nota opcional (para equipo de catálogo o revisión humana)",
            value=str(item.get("decision_note", "")),
            placeholder="Ej. Lista para publicación automática / Revisar talla o género.",
            key=f"dec_note_{item_id}",
        )
        item["decision_note"] = note_val

        b1, b2 = st.columns(2)
        with b1:
            if st.button(
                "✅ Agregar al catálogo",
                type="primary",
                width="stretch",
                help="Marca esta prenda como aprobada y lista para enviarse al catálogo privado con su metadata ajustada.",
                key=f"btn_add_cat_{item_id}",
            ):
                item["decision"] = "catalogo"
                _persist_item(item)
                st.toast(f"{result.sku} marcada para agregar al catálogo", icon="✅")
                st.rerun()
        with b2:
            if st.button(
                "⚠️ Mandar a revisión humana",
                type="secondary",
                width="stretch",
                help="Separa esta prenda en la lista de revisión humana para validar manualmente antes de publicar.",
                key=f"btn_send_rev_{item_id}",
            ):
                item["decision"] = "revision_humana"
                _persist_item(item)
                st.toast(f"{result.sku} enviada a revisión humana", icon="🔍")
                st.rerun()

        if st.button(
            "🗑️ Quitar esta prenda del historial guardado",
            width="stretch",
            key=f"btn_del_hist_{item_id}",
        ):
            delete_analyzed_item(result.sku, store_dir=DEFAULT_STORE_DIR)
            remaining = [it for it in items if it["output"].sku.lower() != result.sku.lower()]  # type: ignore[union-attr]
            st.session_state["batch_items"] = remaining
            st.session_state["active_item_idx"] = 0
            if not remaining:
                _set_step(STEP_UPLOAD)
            st.toast(f"{result.sku} eliminada del historial guardado", icon="🗑️")
            st.rerun()

        # En lotes grandes (ej. 40 prendas), salto inmediato a la siguiente pendiente
        pending_next = [
            i for i, it in enumerate(items) if i != active_idx and it["decision"] == "pendiente"
        ]
        if pending_next:
            st.button(
                f"Siguiente prenda pendiente → ({len(pending_next)} restante/s)",
                width="stretch",
                on_click=_set_active_idx,
                args=(pending_next[0],),
                key=f"next_pend_{item_id}",
            )

    # Salida estructurada lista para conectar con el catálogo privado
    with st.container(border=True):
        st.markdown("#### Salida estructurada lista para integración")
        st.caption(
            "Descarga la metadata ajustada de esta prenda o del lote aprobado para conectarla "
            "directamente al catálogo privado de la tienda."
        )

        card_asset = format_image_for_offcorss(
            image_source=image_bytes,
            sku=result.sku,
            preset_key="card_standard",
            fit_mode="contain",
            bg_mode="auto",
            margin_pct=4.0,
            output_format="WEBP",
        )
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "⬇️ Ficha JSON",
                data=json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
                file_name=f"{result.sku.lower()}_catalogo.json",
                mime="application/json",
                width="stretch",
                key=f"dec_dl_json_{item_id}",
            )
        with d2:
            st.download_button(
                "⬇️ Ficha CSV",
                data=_output_to_csv_bytes([result]),
                file_name=f"{result.sku.lower()}_catalogo.csv",
                mime="text/csv",
                width="stretch",
                key=f"dec_dl_csv_{item_id}",
            )
        with d3:
            st.download_button(
                "⬇️ Imagen card",
                data=card_asset.data,
                file_name=card_asset.filename,
                mime="image/webp",
                width="stretch",
                key=f"dec_dl_img_{item_id}",
            )

        approved_outputs = [it["output"] for it in items if it["decision"] == "catalogo"]  # type: ignore[misc]
        human_outputs = [it["output"] for it in items if it["decision"] == "revision_humana"]  # type: ignore[misc]
        if len(items) > 1 or approved_outputs or human_outputs:
            st.divider()
            export_targets = approved_outputs if approved_outputs else [it["output"] for it in items]
            label_scope = (
                f"listas para catálogo ({len(approved_outputs)})"
                if approved_outputs
                else f"lote completo ({len(items)})"
            )
            e1, e2 = st.columns(2)
            with e1:
                st.download_button(
                    f"⬇️ Exportar {label_scope} (JSON)",
                    data=json.dumps([o.model_dump() for o in export_targets], ensure_ascii=False, indent=2),  # type: ignore[union-attr]
                    file_name="catalogo_integracion.json",
                    mime="application/json",
                    width="stretch",
                    key="batch_dl_cat_json",
                )
            with e2:
                st.download_button(
                    f"⬇️ Exportar {label_scope} (CSV)",
                    data=_output_to_csv_bytes(export_targets),  # type: ignore[arg-type]
                    file_name="catalogo_integracion.csv",
                    mime="text/csv",
                    width="stretch",
                    key="batch_dl_cat_csv",
                )
            if human_outputs:
                st.download_button(
                    f"⬇️ Descargar lista para revisión humana ({len(human_outputs)} prenda/s · CSV)",
                    data=_output_to_csv_bytes(human_outputs),  # type: ignore[arg-type]
                    file_name="revision_humana_lote.csv",
                    mime="text/csv",
                    width="stretch",
                    key="batch_dl_rev_csv",
                )

    nav_l, nav_r = st.columns(2)
    with nav_l:
        st.button("← Paso 3 · Vista E-Commerce", width="stretch", on_click=_set_step, args=(STEP_ECOM,))
    with nav_r:
        st.button("Analizar nuevas fotos", width="stretch", on_click=_set_step, args=(STEP_UPLOAD,))


def _render_pilot_roadmap_page(ollama_ok: bool) -> None:
    """Documento del piloto interno conservado aparte para consulta posterior."""
    st.subheader("🗺️ Ruta del Piloto Interno")
    c1, c2 = st.columns(2)
    c1.metric("Motor local", "✅ Conectado" if ollama_ok else "⚠️ Desconectado")
    c2.metric("Muestras disponibles", str(len(_list_sample_images())))

    st.divider()
    if PILOT_DOC_FILE.is_file():
        pilot_md = PILOT_DOC_FILE.read_text(encoding="utf-8")
        st.download_button(
            label="⬇️ Descargar documento (.md)",
            data=pilot_md.encode("utf-8"),
            file_name="propuesta_piloto_offcorss.md",
            mime="text/markdown",
        )
        st.markdown(pilot_md)
    else:
        st.warning(f"No se encontró `{PILOT_DOC_FILE}`.")


def main() -> None:
    _init_session_state()
    preferred_model, _ = resolve_active_ollama_model(
        fallback_default=DEFAULT_MODEL,
        ollama_url=DEFAULT_OLLAMA_URL,
    )
    active_model = str(st.session_state.get("active_vlm_model") or preferred_model)
    ollama_ok = check_ollama_health(ollama_url=DEFAULT_OLLAMA_URL, model=active_model)

    with st.sidebar:
        st.markdown("### Menú")
        section = st.radio(
            "Sección",
            options=["Catalogación paso a paso", "Ruta piloto interno"],
            index=0,
            label_visibility="collapsed",
        )
        st.divider()
        if ollama_ok:
            st.success("Motor local conectado")
        else:
            st.warning("Motor local desconectado")
        save_plot = st.toggle("Guardar gráfico de color", value=True)

    if section == "Ruta piloto interno":
        _render_pilot_roadmap_page(ollama_ok=ollama_ok)
        return

    st.title("👕 OFFCORSS · Catálogo desde Foto")
    st.caption("Flujo paso a paso centrado en el resultado del producto.")

    selected_step = st.segmented_control(
        "Progreso",
        options=STEPS,
        key="active_step",
        label_visibility="collapsed",
        width="stretch",
    )
    if selected_step is None:
        selected_step = str(st.session_state.get("last_valid_step", STEP_UPLOAD))
    else:
        st.session_state["last_valid_step"] = selected_step

    st.space("small")

    if selected_step == STEP_UPLOAD:
        _render_step_upload(ollama_ok=ollama_ok, save_plot=save_plot)
    elif selected_step == STEP_REVIEW:
        _render_step_review(ollama_ok=ollama_ok)
    elif selected_step == STEP_ECOM:
        _render_step_ecommerce()
    else:
        _render_step_decision()


if __name__ == "__main__":
    main()
