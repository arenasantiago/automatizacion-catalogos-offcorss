"""Módulo 6: Formateador de imágenes y assets listos para e-commerce OFFCORSS (VTEX).

Ajusta cualquier fotografía de prenda a las proporciones, fondo y peso recomendados
por las cards y fichas de producto (PDP) de https://www.offcorss.com/:
- Relación de aspecto de card: 2:3 (6:9), estándar 800x1200 px y HD 1600x2400 px
- Fondo neutro de estudio OFFCORSS: #F1F1F3 (o muestreado de los bordes de la foto)
- Salida optimizada en WebP / JPG / PNG y paquete ZIP listo para carga en VTEX/PIM
"""

from __future__ import annotations

import base64
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from src.exporter import export_csv
from src.ingestion import _normalize_to_rgb
from src.schemas import (
    CreativePolicyLevel,
    PipelineOutput,
    VisualModelRiskReport,
    VisualRiskItem,
)
from src.vision_cv import _estimate_background_rgb, rgb_to_hex

# Tokens visuales verificados en https://www.offcorss.com/
OFFCORSS_BRAND = {
    "yellow": "#FFDB00",
    "black": "#000000",
    "dark_gray": "#2D2D2D",
    "title_gray": "#242424",
    "eyebrow_gray": "#9A9A9A",
    "muted_gray": "#8A90A5",
    "red_sale": "#D22C07",
    "tag_green": "#52895F",
    "card_bg": "#F1F1F3",
    "page_bg": "#F9F9F9",
    "border_light": "#DFE2EB",
}

OFFCORSS_CARD_BG_RGB: Tuple[int, int, int] = (241, 241, 243)  # #F1F1F3
VTEX_RECOMMENDED_MAX_KB = 300.0

PresetKey = Literal["card_standard", "pdp_hd", "square_catalog"]
FitMode = Literal["contain", "cover"]
BgMode = Literal["auto", "offcorss_gray", "pure_white", "editorial_tint"]
ExportFormat = Literal["WEBP", "JPEG", "PNG"]


@dataclass(frozen=True)
class EcommercePreset:
    """Especificación de tamaño y uso para publicación en offcorss.com."""

    key: PresetKey
    label: str
    width: int
    height: int
    aspect_label: str
    description: str


OFFCORSS_PRESETS: Dict[PresetKey, EcommercePreset] = {
    "card_standard": EcommercePreset(
        key="card_standard",
        label="Card estándar offcorss.com (800×1200 · 2:3)",
        width=800,
        height=1200,
        aspect_label="2:3 (6:9)",
        description="Formato exacto de las cards de vitrina y categorías en offcorss.com.",
    ),
    "pdp_hd": EcommercePreset(
        key="pdp_hd",
        label="PDP Zoom HD offcorss.com (1600×2400 · 2:3)",
        width=1600,
        height=2400,
        aspect_label="2:3 (6:9)",
        description="Alta resolución 2× recomendada para zoom en página de detalle de producto.",
    ),
    "square_catalog": EcommercePreset(
        key="square_catalog",
        label="Catálogo cuadrado (1200×1200 · 1:1)",
        width=1200,
        height=1200,
        aspect_label="1:1",
        description="Formato cuadrado alternativo útil para marketplaces y piezas sociales.",
    ),
}


@dataclass
class FormattedAsset:
    """Imagen ajustada al formato de offcorss.com lista para vista previa y descarga."""

    preset: EcommercePreset
    fit_mode: FitMode
    bg_hex: str
    image: Image.Image
    output_format: ExportFormat
    data: bytes
    size_kb: float
    meets_vtex_weight: bool
    filename: str
    data_uri: str


def _resolve_background_rgb(
    rgb_img: Image.Image,
    bg_mode: BgMode,
    accent_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int]:
    """Resuelve el color de relleno para modo `contain` evitando cortes bruscos."""
    if bg_mode == "pure_white":
        return (255, 255, 255)
    if bg_mode == "offcorss_gray":
        return OFFCORSS_CARD_BG_RGB
    if bg_mode == "editorial_tint":
        base = accent_rgb if accent_rgb is not None else (210, 198, 184)
        # Tinte editorial ultra-suave (92% blanco + 8% tono real de la prenda) sin alterar la prenda
        return (
            int(np.clip(round(255 * 0.92 + base[0] * 0.08), 225, 250)),
            int(np.clip(round(255 * 0.92 + base[1] * 0.08), 225, 250)),
            int(np.clip(round(255 * 0.92 + base[2] * 0.08), 225, 250)),
        )

    arr = np.asarray(rgb_img, dtype=np.uint8)
    est = _estimate_background_rgb(arr)
    # Si el fondo estimado es muy oscuro/saturado (ej. foto exterior), preferir gris estudio OFFCORSS
    if float(np.mean(est)) < 185.0:
        return OFFCORSS_CARD_BG_RGB
    return (
        int(np.clip(round(est[0]), 0, 255)),
        int(np.clip(round(est[1]), 0, 255)),
        int(np.clip(round(est[2]), 0, 255)),
    )


def format_image_for_offcorss(
    image_source: Image.Image | Path | bytes,
    sku: str = "PRENDA",
    preset_key: PresetKey = "card_standard",
    fit_mode: FitMode = "contain",
    bg_mode: BgMode = "auto",
    margin_pct: float = 4.0,
    focal_y: float = 0.45,
    output_format: ExportFormat = "WEBP",
    quality: int = 88,
    accent_rgb: Optional[Tuple[int, int, int]] = None,
) -> FormattedAsset:
    """Ajusta una imagen al lienzo exacto de offcorss.com y devuelve los bytes listos para descargar."""
    if isinstance(image_source, Image.Image):
        raw = image_source.copy()
    elif isinstance(image_source, Path):
        with Image.open(image_source) as opened:
            opened.load()
            raw = opened.copy()
    else:
        with Image.open(io.BytesIO(image_source)) as opened:
            opened.load()
            raw = opened.copy()

    rgb_img = _normalize_to_rgb(raw)
    preset = OFFCORSS_PRESETS[preset_key]
    target_w, target_h = preset.width, preset.height
    bg_rgb = _resolve_background_rgb(rgb_img, bg_mode=bg_mode, accent_rgb=accent_rgb)
    bg_hex = rgb_to_hex(bg_rgb)

    if fit_mode == "cover":
        clamped_y = max(0.0, min(1.0, focal_y))
        canvas = ImageOps.fit(
            rgb_img,
            (target_w, target_h),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, clamped_y),
        )
    else:
        clamped_margin = max(0.0, min(20.0, margin_pct)) / 100.0
        inner_w = max(1, round(target_w * (1.0 - 2.0 * clamped_margin)))
        inner_h = max(1, round(target_h * (1.0 - 2.0 * clamped_margin)))

        src_w, src_h = rgb_img.size
        scale = min(inner_w / float(src_w), inner_h / float(src_h))
        new_w = max(1, round(src_w * scale))
        new_h = max(1, round(src_h * scale))
        resized = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (target_w, target_h), bg_rgb)
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))

    buf = io.BytesIO()
    fmt = output_format.upper()
    if fmt == "WEBP":
        canvas.save(buf, format="WEBP", quality=quality, method=6)
        ext, mime = "webp", "image/webp"
    elif fmt == "JPEG":
        canvas.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
        ext, mime = "jpg", "image/jpeg"
    else:
        canvas.save(buf, format="PNG", optimize=True)
        ext, mime = "png", "image/png"

    raw_bytes = buf.getvalue()
    size_kb = round(len(raw_bytes) / 1024.0, 1)
    safe_sku = sku.strip().lower().replace(" ", "-") or "prenda"
    filename = f"{safe_sku}_offcorss_{target_w}x{target_h}.{ext}"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    data_uri = f"data:{mime};base64,{b64}"

    return FormattedAsset(
        preset=preset,
        fit_mode=fit_mode,
        bg_hex=bg_hex,
        image=canvas,
        output_format=output_format,
        data=raw_bytes,
        size_kb=size_kb,
        meets_vtex_weight=(size_kb <= VTEX_RECOMMENDED_MAX_KB),
        filename=filename,
        data_uri=data_uri,
    )


def estimate_sizes_for_age(rango_edad: Optional[str]) -> List[str]:
    """Devuelve tallas representativas de OFFCORSS según rango de edad estimado."""
    if not rango_edad:
        return ["2T", "3T", "4T", "5T", "6"]
    norm = rango_edad.lower()
    if "mes" in norm or "0-24" in norm:
        return ["3M", "6M", "9M", "12M", "18M", "24M"]
    if "8-14" in norm or "10" in norm or "12" in norm:
        return ["8", "10", "12", "14", "16"]
    return ["2T", "3T", "4T", "5T", "6"]


def format_cop_price(value: int) -> str:
    """Formatea un precio entero en pesos colombianos al estilo offcorss.com ('$ 79.990')."""
    clamped = max(0, int(value))
    return "$ " + f"{clamped:,}".replace(",", ".")


def build_ecommerce_zip_bundle(
    image_source: Image.Image | Path | bytes,
    sku: str,
    fit_mode: FitMode = "contain",
    bg_mode: BgMode = "auto",
    margin_pct: float = 4.0,
    focal_y: float = 0.45,
    pipeline_output: Optional[PipelineOutput] = None,
) -> Tuple[bytes, str]:
    """Empaqueta imágenes ajustadas (800×1200 + 1600×2400 WebP/JPG) y ficha JSON/CSV en un ZIP."""
    safe_sku = sku.strip().lower().replace(" ", "-") or "prenda"
    card_webp = format_image_for_offcorss(
        image_source,
        sku=sku,
        preset_key="card_standard",
        fit_mode=fit_mode,
        bg_mode=bg_mode,
        margin_pct=margin_pct,
        focal_y=focal_y,
        output_format="WEBP",
    )
    card_jpg = format_image_for_offcorss(
        image_source,
        sku=sku,
        preset_key="card_standard",
        fit_mode=fit_mode,
        bg_mode=bg_mode,
        margin_pct=margin_pct,
        focal_y=focal_y,
        output_format="JPEG",
    )
    pdp_webp = format_image_for_offcorss(
        image_source,
        sku=sku,
        preset_key="pdp_hd",
        fit_mode=fit_mode,
        bg_mode=bg_mode,
        margin_pct=margin_pct,
        focal_y=focal_y,
        output_format="WEBP",
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"imagenes/{card_webp.filename}", card_webp.data)
        zf.writestr(f"imagenes/{card_jpg.filename}", card_jpg.data)
        zf.writestr(f"imagenes/{pdp_webp.filename}", pdp_webp.data)

        if pipeline_output is not None:
            zf.writestr(
                f"ficha/{safe_sku}_catalogo.json",
                json.dumps(pipeline_output.model_dump(), ensure_ascii=False, indent=2),
            )
            import tempfile

            with tempfile.TemporaryDirectory() as tmp_dir:
                csv_path = export_csv([pipeline_output], Path(tmp_dir) / f"{safe_sku}_catalogo.csv")
                zf.writestr(f"ficha/{safe_sku}_catalogo.csv", csv_path.read_bytes())

    return zip_buf.getvalue(), f"{safe_sku}_pack_offcorss.zip"


def generate_controlled_visual_variations(
    image_source: Image.Image | Path | bytes,
    sku: str,
    dominant_rgb: Optional[Tuple[int, int, int]] = None,
    margin_pct: float = 5.0,
) -> List[Tuple[str, str, FormattedAsset]]:
    """Genera 3 variaciones controladas y deterministas (0% alteración de píxeles de la prenda).

    Cubre e-commerce propio (estudio OFFCORSS), marketplaces (blanco puro) y pieza editorial suave.
    """
    specs: List[Tuple[str, str, PresetKey, BgMode]] = [
        (
            "Lienzo Estudio OFFCORSS (#F1F1F3)",
            "Encuadre determinista 2:3 (800×1200) sobre lienzo neutro oficial de offcorss.com (sin segmentación ni edición de la prenda).",
            "card_standard",
            "offcorss_gray",
        ),
        (
            "Lienzo Marketplace Blanco (#FFFFFF)",
            "Encuadre determinista 1:1 (1200×1200) sobre lienzo blanco puro para marketplaces (preserva 100% la foto original).",
            "square_catalog",
            "pure_white",
        ),
        (
            "Lienzo Editorial Suave (paleta CV)",
            "Encuadre determinista 2:3 sobre lienzo pastel derivado del color CV real de la prenda para banners y redes.",
            "card_standard",
            "editorial_tint",
        ),
    ]
    variations: List[Tuple[str, str, FormattedAsset]] = []
    for title, desc, preset_key, bg_mode in specs:
        asset = format_image_for_offcorss(
            image_source=image_source,
            sku=f"{sku}_{bg_mode}",
            preset_key=preset_key,
            fit_mode="contain",
            bg_mode=bg_mode,
            margin_pct=margin_pct,
            output_format="WEBP",
            accent_rgb=dominant_rgb,
        )
        variations.append((title, desc, asset))
    return variations


def evaluate_visual_model_risks(output: PipelineOutput) -> VisualModelRiskReport:
    """Evalúa riesgos y límites reales de usar modelos de imagen (visión y generación) sobre esta prenda."""
    enr = output.metadata_enriquecida
    ev = output.evaluacion_foto
    clip = output.clasificacion_visual
    cal = output.calidad_cv
    conf = output.confianza_extraccion

    tipo_toma = clip.tipo_toma if (clip is not None and clip.confianza_toma >= 0.72) else (
        ev.tipo_toma if ev is not None else "otro"
    )
    has_minor_model = tipo_toma == "con modelo"

    pattern_low = enr.estampado_patron.lower()
    has_print_or_license = (
        enr.linea == "Licencias"
        or any(
            kw in pattern_low
            for kw in ("estamp", "tipogr", "gráf", "graf", "logo", "letra", "texto", "personaje", "animal")
        )
        or any(
            kw in " ".join(enr.detalles_visibles).lower()
            for kw in ("estamp", "logo", "bordado", "parche", "texto")
        )
    )

    color_low = output.color_cv.nombre_aproximado.lower()
    is_extreme_tone = color_low in {"negro", "blanco", "blanco hueso"}

    riesgos: List[VisualRiskItem] = []

    if has_minor_model:
        riesgos.append(
            VisualRiskItem(
                categoria="Protección de menores y ética (Moda infantil)",
                nivel="ALTO",
                riesgo="Modificar, reemplazar o sintetizar rostros/cuerpos de modelos infantiles con IA generativa expone a riesgos legales (Ley 1581 / derechos de imagen de menores) y artefactos anatómicos.",
                limite_modelo="Los modelos generativos (SDXL/Flux/inpainting) no garantizan fidelidad anatómica ni trazabilidad legal sobre menores.",
                mitigacion="Bloquear IA generativa sobre fotos con modelo; permitir únicamente encuadre, fondo exterior y mockups deterministas sin tocar a la persona.",
            )
        )

    if has_print_or_license:
        riesgos.append(
            VisualRiskItem(
                categoria="Fidelidad de estampados, tipografía y licencias",
                nivel="ALTO",
                riesgo=f"Estampado detectado ('{enr.estampado_patron}'): un modelo generativo deforma letras, bordados y logos licenciados, generando incumplimiento de marca y devoluciones.",
                limite_modelo="La difusión/inpainting re-sintetiza píxeles vecinos y corrompe texto pequeño o artes con licencia.",
                mitigacion="Aplicar solo variaciones deterministas de lienzo/fondo preservando al 100% los píxeles originales de la prenda.",
            )
        )

    riesgos.append(
        VisualRiskItem(
            categoria="Fidelidad cromática y devoluciones (Ley 1480)",
            nivel="ALTO" if is_extreme_tone else "MEDIO",
            riesgo=(
                f"Color dominante '{output.color_cv.nombre_aproximado}' ({output.color_cv.hex}): "
                "cambios de iluminación sintética o re-generación alteran el tono percibido y causan devoluciones por 'producto distinto a la foto'."
            ),
            limite_modelo="Los modelos de imagen alteran el balance de blancos/RGB y pueden inventar botones, costuras o bolsillos inexistentes.",
            mitigacion="Anclar color con K-Means/HSV determinista y validar visualmente antes de publicar en VTEX.",
        )
    )

    if cal is not None and (cal.nivel_calidad != "ALTA" or not cal.fondo_uniforme):
        riesgos.append(
            VisualRiskItem(
                categoria="Calidad técnica de la fotografía fuente",
                nivel="MEDIO",
                riesgo=f"Calidad CV={cal.nivel_calidad} ({cal.resolucion}, fondo uniforme={'Sí' if cal.fondo_uniforme else 'No'}): dificulta segmentación limpia y lectura de detalles.",
                limite_modelo="Ningún modelo local (ni CV ni VLM) recupera detalle perdido por desenfoque o baja resolución.",
                mitigacion="Solicitar foto ≥800 px con fondo neutro de estudio antes de publicar en PDP zoom HD.",
            )
        )

    if conf is not None and conf.indice_confianza < conf.umbral_fallback:
        riesgos.append(
            VisualRiskItem(
                categoria="Confianza reducida en extracción automática",
                nivel="MEDIO",
                riesgo=f"Índice híbrido de confianza en {conf.indice_confianza:.0%} (umbral {conf.umbral_fallback:.0%}).",
                limite_modelo="Modelos locales compactos (3B en CPU) requieren validación humana cuando hay contradicción entre señales.",
                mitigacion="Enviar a revisión humana en Paso 2 antes de aprobar en catálogo.",
            )
        )

    from src.hardware_selector import detect_hardware_profile

    hw = detect_hardware_profile()
    if hw.vram_gb >= 8.0:
        hw_cat = f"Capacidad de hardware local ({hw.gpu_name} · {hw.vram_gb:.0f} GB VRAM)"
        hw_risk = (
            f"Este equipo cuenta con GPU local ({hw.gpu_name}, {hw.vram_gb:.0f} GB VRAM), "
            "pero incluso con aceleración GPU los modelos generativos (SDXL/Flux) requieren máscaras estrictas "
            "y control humano para no alterar color ni costuras."
        )
        hw_limit = "La aceleración GPU reduce latencia, pero no elimina alucinaciones geométricas ni riesgos legales en moda infantil."
        hw_mit = "Mantener variaciones deterministas (<0.3 s) como línea base segura y reservar difusión GPU solo para fondos aislados en Fase 2."
    else:
        hw_cat = f"Límite de hardware local ({hw.ram_gb:.0f} GB RAM · {hw.gpu_name})"
        hw_risk = "Ejecutar modelos generativos locales (SDXL/Flux) exige GPU dedicada ≥8–12 GB VRAM; en CPU tarda decenas de minutos por imagen."
        hw_limit = "Entorno local sin GPU dedicada suficiente limita la generación creativa a transformaciones deterministas rápidas (<0.3 s)."
        hw_mit = "Usar variaciones deterministas locales en piloto y evaluar GPU on-premise en Fase 2 solo para fondos aislados con máscara bloqueada."

    riesgos.append(
        VisualRiskItem(
            categoria=hw_cat,
            nivel="BAJO",
            riesgo=hw_risk,
            limite_modelo=hw_limit,
            mitigacion=hw_mit,
        )
    )

    if has_minor_model:
        politica: CreativePolicyLevel = "BLOQUEADO_IA_GENERATIVA"
        resumen = (
            "Foto con modelo infantil: IA generativa BLOQUEADA por protección de menores y fidelidad anatómica. "
            "Solo se permiten encuadres, redimensionado VTEX y variaciones de lienzo deterministas."
        )
        permitido = [
            "Ajuste determinista a Card 800×1200, PDP HD 1600×2400 y Cuadrado 1200×1200 (0% alteración de píxeles)",
            "Mockup interactivo de vitrina offcorss.com y compresión WebP ≤300 KB",
            "Variaciones de margen/fondo exterior sin modificar rostro, cuerpo ni prenda",
        ]
        bloqueado = [
            "Inpainting, outpainting o reemplazo generativo sobre personas/menores",
            "Cambio sintético de pose, rostro, color o textura de la prenda",
        ]
    elif has_print_or_license or is_extreme_tone:
        politica = "SOLO_EDICION_DETERMINISTA"
        resumen = (
            "Prenda con estampado/detalle sensible o tono extremo: se restringe a edición determinista controlada "
            "para evitar deformación de tipografía, logos o color RGB real."
        )
        permitido = [
            "3 variaciones controladas de fondo/lienzo (Estudio #F1F1F3, Blanco #FFFFFF, Editorial suave)",
            "Recorte inteligente, formato VTEX WebP/JPG y mockup de vitrina preservando 100% la prenda",
        ]
        bloqueado = [
            "Regenerar la prenda o aplicar filtros generativos que alteren letras, costuras o tono RGB",
            "Publicar variaciones sin verificación humana de color y estampado",
        ]
    else:
        politica = "VARIACION_FONDO_CONTROLADA"
        resumen = (
            "Prenda lisa en fondo plano: apta para variaciones controladas de fondo/mockup deterministas "
            "y, en Fase 2 con GPU, para fondos de ambiente con máscara estricta de la prenda bloqueada."
        )
        permitido = [
            "3 variaciones controladas de fondo/lienzo (Estudio #F1F1F3, Blanco #FFFFFF, Editorial suave)",
            "En Fase 2 con GPU local: fondo de escena controlado manteniendo intacta la máscara de la prenda",
        ]
        bloqueado = [
            "Alterar silueta, color dominante o añadir accesorios/botones inexistentes en la prenda",
            "Publicación automática sin aprobación humana (Human-in-the-Loop)",
        ]

    limites_vision = [
        "Atributos invisibles: ningún modelo de visión puede conocer composición textil (% algodón/elastano), gramaje, precio ni tallaje exacto sin ERP o foto de etiqueta.",
        "Vista parcial: con una sola foto frontal no puede verificar espalda, broches ocultos, forros ni bolsillos traseros.",
        "Dependencia de luz y encuadre: tonos muy oscuros o fondos complejos reducen contraste de costuras y texto pequeño.",
        "Control obligatorio: FashionCLIP + VLM local aceleran el borrador, pero la aprobación final en VTEX siempre es humana.",
    ]

    return VisualModelRiskReport(
        politica_creativa=politica,
        resumen_politica=resumen,
        permitido=permitido,
        bloqueado=bloqueado,
        limites_modelo_vision=limites_vision,
        riesgos_detectados=riesgos,
    )
