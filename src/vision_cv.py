"""Módulo 2: Visión determinista para paleta cromática (K-Means + HSV) y calidad de foto."""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

from src.schemas import CalidadFotoNivel, ColorInfo, ColorSwatch, ImageQualityCV, ZoneSubsampleInfo

# Paleta comercial cromática en español (nombre -> RGB aproximado)
# Los tonos acromáticos (negro, blanco, grises) se resuelven directamente por HSV.
CHROMATIC_COLORS: dict[str, Tuple[int, int, int]] = {
    "Blanco hueso": (235, 230, 218),
    "Azul marino": (22, 36, 68),
    "Azul oscuro": (35, 55, 105),
    "Azul rey": (30, 80, 185),
    "Azul claro": (125, 175, 225),
    "Rojo": (185, 25, 35),
    "Vinotinto": (110, 22, 38),
    "Rosado": (225, 110, 150),
    "Rosado pastel": (240, 185, 205),
    "Verde": (45, 135, 70),
    "Verde oscuro": (28, 75, 45),
    "Verde oliva": (105, 115, 60),
    "Amarillo": (235, 200, 45),
    "Mostaza": (195, 145, 35),
    "Naranja": (225, 115, 35),
    "Beige": (210, 190, 155),
    "Café": (110, 72, 45),
    "Café oscuro": (48, 32, 24),
    "Morado": (110, 55, 145),
    "Lila": (185, 150, 210),
}
_CHROMATIC_NAMES: Tuple[str, ...] = tuple(CHROMATIC_COLORS.keys())
_CHROMATIC_RGB_MATRIX: np.ndarray = np.array(
    list(CHROMATIC_COLORS.values()), dtype=np.float32
)

STANDARD_ASPECT_RATIOS: List[Tuple[str, float]] = [
    ("1:1", 1.0),
    ("4:5", 0.8),
    ("3:4", 0.75),
    ("2:3", 2.0 / 3.0),
    ("9:16", 9.0 / 16.0),
    ("5:4", 1.25),
    ("4:3", 4.0 / 3.0),
    ("3:2", 1.5),
    ("16:9", 16.0 / 9.0),
]

_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convierte una tupla RGB a código hexadecimal estándar (#RRGGBB)."""
    r, g, b = rgb
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hex_code: str) -> Optional[Tuple[int, int, int]]:
    """Convierte un código hexadecimal (#RRGGBB) a tupla RGB o devuelve None si no es válido."""
    match = _HEX_COLOR_RE.match(hex_code.strip())
    if not match:
        return None
    raw = match.group(1)
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


def rgb_to_spanish_color_name(rgb: Tuple[int, int, int]) -> str:
    """Asigna un nombre comercial en español al color RGB combinando reglas HSV y paleta."""
    r, g, b = rgb
    _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

    # Reglas directas para tonos acromáticos (negro, blanco, grises)
    # Distinguir negro puro de tonos muy oscuros pero saturados (ej. azul marino o vinotinto)
    if v < 0.10 or (v < 0.18 and s < 0.25):
        return "Negro"
    if s < 0.12:
        if v > 0.86:
            return "Blanco"
        if v > 0.70:
            return "Gris claro"
        if v > 0.38:
            return "Gris"
        return "Gris oscuro"

    # Para tonos cromáticos, buscar el vecino más cercano vectorizado en NumPy
    target = np.array([r, g, b], dtype=np.float32)
    dists = np.linalg.norm(_CHROMATIC_RGB_MATRIX - target, axis=1)
    return _CHROMATIC_NAMES[int(np.argmin(dists))]


def _extract_border_pixels(arr: np.ndarray) -> np.ndarray:
    """Extrae los píxeles del marco exterior (6%) para estimar el fondo."""
    h, w, _ = arr.shape
    margin_y = max(4, int(h * 0.06))
    margin_x = max(4, int(w * 0.06))
    return np.concatenate(
        [
            arr[:margin_y, :, :].reshape(-1, 3),
            arr[-margin_y:, :, :].reshape(-1, 3),
            arr[:, :margin_x, :].reshape(-1, 3),
            arr[:, -margin_x:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)


def estimate_background_rgb(arr: np.ndarray) -> np.ndarray:
    """Estima el color de fondo de estudio usando la mediana de los bordes de la imagen."""
    return np.median(_extract_border_pixels(arr), axis=0).astype(np.float32)


_estimate_background_rgb = estimate_background_rgb


def _merge_similar_clusters(
    centers: np.ndarray,
    counts: np.ndarray,
    merge_distance: float = 26.0,
) -> List[ColorSwatch]:
    """Agrupa clústeres muy cercanos o con el mismo nombre comercial y ordena por cobertura."""
    total_pixels = float(counts.sum())
    if total_pixels <= 0:
        return []

    order = np.argsort(counts)[::-1]
    groups: List[dict] = []

    for idx in order:
        center = centers[idx].astype(np.float32)
        count = float(counts[idx])
        rgb_tuple = (
            int(np.clip(round(center[0]), 0, 255)),
            int(np.clip(round(center[1]), 0, 255)),
            int(np.clip(round(center[2]), 0, 255)),
        )
        name = rgb_to_spanish_color_name(rgb_tuple)

        merged = False
        for group in groups:
            dist = float(np.linalg.norm(center - group["center"]))
            if name == group["name"] or dist < merge_distance:
                new_total = group["count"] + count
                group["center"] = (group["center"] * group["count"] + center * count) / new_total
                group["count"] = new_total
                merged = True
                break

        if not merged:
            groups.append({"center": center, "count": count, "name": name})

    groups.sort(key=lambda g: g["count"], reverse=True)

    kept_groups = [
        g for i, g in enumerate(groups)
        if (g["count"] / total_pixels) * 100.0 >= 3.0 or i == 0
    ]
    kept_total = sum(float(g["count"]) for g in kept_groups) or total_pixels

    swatches: List[ColorSwatch] = []
    for group in kept_groups:
        pct = round((float(group["count"]) / kept_total) * 100.0, 1)
        c = group["center"]
        rgb = (
            int(np.clip(round(c[0]), 0, 255)),
            int(np.clip(round(c[1]), 0, 255)),
            int(np.clip(round(c[2]), 0, 255)),
        )
        swatches.append(
            ColorSwatch(
                hex=rgb_to_hex(rgb),
                nombre_aproximado=rgb_to_spanish_color_name(rgb),
                rgb=list(rgb),
                porcentaje=pct,
            )
        )
    return swatches


@dataclass
class ClusterAnalysis:
    """Resultado detallado del submuestreo y clustering K-Means para inspección/gráficas."""

    color_info: ColorInfo
    bg_rgb: Tuple[int, int, int]
    border_std: float
    foreground_ratio_pct: float
    sample_pixels: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    dominant_idx: int


def analyze_color_clusters(
    img: Image.Image,
    n_clusters: int = 4,
    bg_distance_threshold: float = 28.0,
    max_samples: int = 10_000,
) -> ClusterAnalysis:
    """Ejecuta recorte central, filtrado de fondo, submuestreo y K-Means devolviendo paleta completa."""
    rgb_img = img.convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = arr.shape

    border_pixels = _extract_border_pixels(arr)
    bg_rgb = np.median(border_pixels, axis=0).astype(np.float32)
    border_std = float(np.mean(np.std(border_pixels, axis=0)))

    # Región central enfocada en la prenda (evita bordes, rostro y calzado en fotos con modelo)
    y1, y2 = int(h * 0.20), int(h * 0.85)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    roi = arr[y1:y2, x1:x2, :].reshape(-1, 3).astype(np.float32)

    # Filtrar fondo estimado (solo excluir blancos puros si el fondo también es blanco puro)
    dist_to_bg = np.linalg.norm(roi - bg_rgb, axis=1)
    bg_is_pure_white = bool(bg_rgb[0] > 246 and bg_rgb[1] > 246 and bg_rgb[2] > 246)
    if bg_is_pure_white:
        is_pure_white = (roi[:, 0] > 245) & (roi[:, 1] > 245) & (roi[:, 2] > 245)
        fg_mask = (dist_to_bg > bg_distance_threshold) & (~is_pure_white)
    else:
        fg_mask = dist_to_bg > bg_distance_threshold
    fg_pixels = roi[fg_mask]
    foreground_ratio_pct = round((len(fg_pixels) / float(max(1, len(roi)))) * 100.0, 1)

    # Fallback seguro si la prenda es completamente blanca/clara
    if len(fg_pixels) < 50:
        fg_pixels = roi[dist_to_bg > (bg_distance_threshold * 0.5)]
    if len(fg_pixels) < 50:
        fg_pixels = roi

    # Submuestreo determinista para mantener baja latencia en CPU
    if len(fg_pixels) > max_samples:
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(fg_pixels), size=max_samples, replace=False)
        fg_pixels = fg_pixels[idx]

    effective_clusters = min(n_clusters, max(1, len(fg_pixels)))
    kmeans = KMeans(n_clusters=effective_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(fg_pixels)

    counts = np.bincount(labels)
    dominant_idx = int(np.argmax(counts))
    paleta = _merge_similar_clusters(kmeans.cluster_centers_, counts)

    if paleta:
        primary = paleta[0]
        color_info = ColorInfo(
            hex=primary.hex,
            nombre_aproximado=primary.nombre_aproximado,
            rgb=primary.rgb,
            porcentaje_dominante=primary.porcentaje,
            paleta=paleta,
        )
    else:
        center = kmeans.cluster_centers_[dominant_idx]
        dominant_rgb = (
            int(np.clip(round(center[0]), 0, 255)),
            int(np.clip(round(center[1]), 0, 255)),
            int(np.clip(round(center[2]), 0, 255)),
        )
        color_info = ColorInfo(
            hex=rgb_to_hex(dominant_rgb),
            nombre_aproximado=rgb_to_spanish_color_name(dominant_rgb),
            rgb=list(dominant_rgb),
            porcentaje_dominante=100.0,
            paleta=[
                ColorSwatch(
                    hex=rgb_to_hex(dominant_rgb),
                    nombre_aproximado=rgb_to_spanish_color_name(dominant_rgb),
                    rgb=list(dominant_rgb),
                    porcentaje=100.0,
                )
            ],
        )

    return ClusterAnalysis(
        color_info=color_info,
        bg_rgb=(int(round(bg_rgb[0])), int(round(bg_rgb[1])), int(round(bg_rgb[2]))),
        border_std=round(border_std, 2),
        foreground_ratio_pct=foreground_ratio_pct,
        sample_pixels=fg_pixels,
        labels=labels,
        centers=kmeans.cluster_centers_,
        counts=counts,
        dominant_idx=dominant_idx,
    )


def _detect_roi_from_array(
    arr: np.ndarray,
    bg_rgb: np.ndarray,
    bg_distance_threshold: float = 28.0,
    padding_pct: float = 0.05,
) -> Tuple[int, int, int, int]:
    """Detecta el recuadro (x1, y1, x2, y2) de la prenda desde un arreglo RGB y fondo ya calculados."""
    h, w, _ = arr.shape
    if h < 16 or w < 16:
        return (0, 0, w, h)

    dist_to_bg = np.linalg.norm(arr.astype(np.float32) - bg_rgb.reshape(1, 1, 3), axis=2)
    ys, xs = np.where(dist_to_bg > bg_distance_threshold)
    if len(xs) < max(40, int(w * h * 0.02)):
        return (int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.90))

    x1 = int(np.percentile(xs, 1))
    x2 = int(np.percentile(xs, 99))
    y1 = int(np.percentile(ys, 1))
    y2 = int(np.percentile(ys, 99))

    pad_x = max(4, int(w * padding_pct))
    pad_y = max(4, int(h * padding_pct))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    if (x2 - x1) < int(w * 0.20) or (y2 - y1) < int(h * 0.20):
        return (int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.90))
    return (x1, y1, x2, y2)


def detect_garment_roi_box(
    img: Image.Image,
    bg_distance_threshold: float = 28.0,
    padding_pct: float = 0.05,
) -> Tuple[int, int, int, int]:
    """Detecta el recuadro (x1, y1, x2, y2) de la prenda/sujeto eliminando exceso de fondo uniforme."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return _detect_roi_from_array(
        arr=arr,
        bg_rgb=_estimate_background_rgb(arr),
        bg_distance_threshold=bg_distance_threshold,
        padding_pct=padding_pct,
    )


def smart_crop_garment(
    img: Image.Image,
    bg_distance_threshold: float = 28.0,
    padding_pct: float = 0.06,
) -> Image.Image:
    """Recorta márgenes vacíos de estudio conservando la prenda completa con mayor detalle útil."""
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    x1, y1, x2, y2 = detect_garment_roi_box(
        rgb_img,
        bg_distance_threshold=bg_distance_threshold,
        padding_pct=padding_pct,
    )
    # Solo recortar si efectivamente ahorramos al menos un 12% de área de fondo vacío
    cropped_area = (x2 - x1) * (y2 - y1)
    if cropped_area >= int(w * h * 0.88):
        return rgb_img.copy()
    return rgb_img.crop((x1, y1, x2, y2))


def analyze_three_zone_subsamples(
    img: Image.Image,
    bg_distance_threshold: float = 28.0,
    n_clusters: int = 3,
    max_samples: int = 4_000,
) -> Tuple[List[ZoneSubsampleInfo], List[Image.Image]]:
    """Divide el ROI de la prenda en 3 submuestreos verticales (superior, media/cintura e inferior).

    Devuelve tanto los resúmenes cromáticos deterministas de cada zona como los 3 recortes PIL
    listos para inspección visual del VLM (cuello/pecho, cintura/unión de piezas y parte inferior).
    """
    rgb_img = img.convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = arr.shape
    bg_rgb = _estimate_background_rgb(arr)

    rx1, ry1, rx2, ry2 = _detect_roi_from_array(
        arr=arr,
        bg_rgb=bg_rgb,
        bg_distance_threshold=bg_distance_threshold,
        padding_pct=0.04,
    )
    roi_h = max(3, ry2 - ry1)

    # 3 bandas neutras con ligero solapamiento vertical (sin sesgar hacia una prenda específica)
    zone_specs: List[Tuple[str, str, float, float]] = [
        ("superior", "Zona superior", 0.00, 0.42),
        ("media", "Zona media", 0.28, 0.72),
        ("inferior", "Zona inferior", 0.58, 1.00),
    ]

    zones_info: List[ZoneSubsampleInfo] = []
    zone_crops: List[Image.Image] = []

    for zona_key, etiqueta, rel_start, rel_end in zone_specs:
        zy1 = max(0, ry1 + int(roi_h * rel_start))
        zy2 = min(h, max(zy1 + 2, ry1 + int(roi_h * rel_end)))
        crop = rgb_img.crop((rx1, zy1, rx2, zy2))
        zone_crops.append(crop)

        sub_arr = arr[zy1:zy2, rx1:rx2, :].reshape(-1, 3).astype(np.float32)
        dist_bg = np.linalg.norm(sub_arr - bg_rgb, axis=1)
        bg_is_pure_white = bool(bg_rgb[0] > 246 and bg_rgb[1] > 246 and bg_rgb[2] > 246)
        if bg_is_pure_white:
            is_pure_white = (sub_arr[:, 0] > 245) & (sub_arr[:, 1] > 245) & (sub_arr[:, 2] > 245)
            fg_mask = (dist_bg > bg_distance_threshold) & (~is_pure_white)
        else:
            fg_mask = dist_bg > bg_distance_threshold
        fg_pixels = sub_arr[fg_mask]
        ocupacion = round((len(fg_pixels) / float(max(1, len(sub_arr)))) * 100.0, 1)

        if len(fg_pixels) < 30:
            fg_pixels = sub_arr[dist_bg > (bg_distance_threshold * 0.5)]
        if len(fg_pixels) < 30:
            fg_pixels = sub_arr

        if len(fg_pixels) > max_samples:
            rng = np.random.default_rng(seed=42)
            idx = rng.choice(len(fg_pixels), size=max_samples, replace=False)
            fg_pixels = fg_pixels[idx]

        k = min(n_clusters, max(1, len(fg_pixels)))
        km = KMeans(n_clusters=k, random_state=42, n_init=6)
        labels = km.fit_predict(fg_pixels)
        counts = np.bincount(labels)
        paleta = _merge_similar_clusters(km.cluster_centers_, counts)

        if paleta:
            dom = paleta[0]
            dom_name = dom.nombre_aproximado
            dom_hex = dom.hex
            dom_pct = dom.porcentaje
        else:
            dom_idx = int(np.argmax(counts))
            c = km.cluster_centers_[dom_idx]
            rgb = (
                int(np.clip(round(c[0]), 0, 255)),
                int(np.clip(round(c[1]), 0, 255)),
                int(np.clip(round(c[2]), 0, 255)),
            )
            dom_name = rgb_to_spanish_color_name(rgb)
            dom_hex = rgb_to_hex(rgb)
            dom_pct = 100.0

        zones_info.append(
            ZoneSubsampleInfo(
                zona=zona_key,  # type: ignore[arg-type]
                etiqueta=etiqueta,
                bbox_rel=[
                    round(rx1 / float(max(1, w)), 3),
                    round(zy1 / float(max(1, h)), 3),
                    round(rx2 / float(max(1, w)), 3),
                    round(zy2 / float(max(1, h)), 3),
                ],
                color_dominante=dom_name,
                color_hex=dom_hex,
                porcentaje_dominante=dom_pct,
                ocupacion_pct=ocupacion,
            )
        )

    return zones_info, zone_crops


def build_three_zone_subsample_collage(
    img: Image.Image,
    tile_size: Tuple[int, int] = (140, 140),
    bg_distance_threshold: float = 28.0,
) -> Tuple[Image.Image, List[ZoneSubsampleInfo]]:
    """Construye una tira horizontal compacta de 3 submuestreos (Superior | Media | Inferior).

    Usa dimensiones ligeras alineadas a múltiplos de 28px (ej. 420x140) para inspección de respaldo
    sin disparar la latencia en CPU.
    """
    zones_info, crops = analyze_three_zone_subsamples(
        img=img,
        bg_distance_threshold=bg_distance_threshold,
    )
    tile_w, tile_h = tile_size
    header_h = 22
    content_h = max(32, tile_h - header_h)
    canvas = Image.new("RGB", (tile_w * 3, tile_h), (245, 245, 247))
    draw = ImageDraw.Draw(canvas)

    titles = ["1. SUPERIOR", "2. MEDIA / CINTURA", "3. INFERIOR"]
    for idx, (crop, title) in enumerate(zip(crops, titles)):
        x_off = idx * tile_w
        # Banda de encabezado sutil para orientar al VLM sin tapar la prenda
        draw.rectangle([x_off, 0, x_off + tile_w - 1, header_h - 1], fill=(28, 32, 42))
        draw.text((x_off + 8, 5), title, fill=(255, 255, 255))

        # Ajustar el recorte preservando relación de aspecto (letterbox limpio)
        cw, ch = crop.size
        scale = min(tile_w / float(max(1, cw)), content_h / float(max(1, ch)))
        nw = max(1, round(cw * scale))
        nh = max(1, round(ch * scale))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        paste_x = x_off + (tile_w - nw) // 2
        paste_y = header_h + (content_h - nh) // 2
        canvas.paste(resized, (paste_x, paste_y))

        if idx > 0:
            draw.line([(x_off, 0), (x_off, tile_h)], fill=(180, 185, 195), width=2)

    return canvas, zones_info


def _format_aspect_ratio(width: int, height: int) -> str:
    """Formatea la relación de aspecto aproximándola a formatos fotográficos estándar."""
    if height <= 0:
        return "1:1"
    ratio = width / float(height)
    best_label = f"{ratio:.2f}:1"
    best_diff = float("inf")
    for label, std_ratio in STANDARD_ASPECT_RATIOS:
        diff = abs(ratio - std_ratio)
        if diff < best_diff:
            best_diff = diff
            best_label = label
    if best_diff <= 0.06:
        return best_label
    return f"{ratio:.2f}:1"


def _compute_laplacian_sharpness(gray: np.ndarray) -> float:
    """Calcula la varianza del Laplaciano 2D en NumPy puro como indicador de nitidez."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def analyze_image_quality(
    img: Image.Image,
    original_size: Optional[Tuple[int, int]] = None,
    analysis: Optional[ClusterAnalysis] = None,
) -> ImageQualityCV:
    """Evalúa de forma determinista la calidad técnica de la foto para catálogo e-commerce."""
    rgb_img = img.convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.float32)
    orig_w, orig_h = original_size or rgb_img.size

    if analysis is None:
        analysis = analyze_color_clusters(rgb_img)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness_pct = round(float(np.mean(gray) / 255.0) * 100.0, 1)
    sharpness = round(_compute_laplacian_sharpness(gray), 1)

    fondo_uniforme = analysis.border_std < 20.0
    bg_hex = rgb_to_hex(analysis.bg_rgb)
    occupancy = analysis.foreground_ratio_pct

    observations: List[str] = []
    score = 100

    min_side = min(orig_w, orig_h)
    if min_side < 400:
        score -= 35
        observations.append(
            f"Resolución baja ({orig_w}x{orig_h}px): se recomienda al menos 800px por lado para zoom."
        )
    elif min_side < 700:
        score -= 12
        observations.append(
            f"Resolución media ({orig_w}x{orig_h}px): aceptable para catálogo, ideal ≥800px."
        )
    else:
        observations.append(f"Buena resolución ({orig_w}x{orig_h}px) apta para e-commerce.")

    if sharpness < 25.0:
        score -= 25
        observations.append("Nitidez baja: la foto podría verse ligeramente desenfocada.")
    elif sharpness >= 80.0:
        observations.append("Buena nitidez en contornos y textura de la prenda.")

    if brightness_pct < 22.0:
        score -= 20
        observations.append("Iluminación oscura (subexpuesta); conviene mejorar luz frontal.")
    elif brightness_pct > 96.0:
        score -= 15
        observations.append("Imagen muy clara/sobreexpuesta; podrían perderse detalles en telas claras.")

    if fondo_uniforme:
        observations.append(f"Fondo limpio y uniforme de estudio ({bg_hex}).")
    else:
        score -= 10
        observations.append("Fondo no uniforme (posible escena o exterior); revisar consistencia visual.")

    if occupancy < 15.0:
        score -= 15
        observations.append("La prenda ocupa poca área en el encuadre central; considerar recorte más cercano.")

    nivel: CalidadFotoNivel
    if score >= 80:
        nivel = "ALTA"
    elif score >= 55:
        nivel = "MEDIA"
    else:
        nivel = "BAJA"

    return ImageQualityCV(
        resolucion=f"{orig_w}x{orig_h}",
        relacion_aspecto=_format_aspect_ratio(orig_w, orig_h),
        nitidez_score=sharpness,
        brillo_promedio=brightness_pct,
        fondo_uniforme=fondo_uniforme,
        color_fondo_hex=bg_hex,
        ocupacion_prenda_pct=occupancy,
        nivel_calidad=nivel,
        observaciones=observations,
    )


def plot_color_clusters(
    img: Image.Image,
    analysis: ClusterAnalysis,
    title: str,
    output_path: str | Path,
    max_plot_points: int = 2_000,
) -> Path:
    """Genera un panel 2D limpio: (1) Foto + zona ROI, (2) Dispersión 2D HSV, (3) Paleta K-Means."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pixels = analysis.sample_pixels
    if len(pixels) > max_plot_points:
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(pixels), size=max_plot_points, replace=False)
        plot_pixels = pixels[idx]
    else:
        plot_pixels = pixels

    def _to_sv(rgb_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        norm = np.clip(rgb_arr / 255.0, 0.0, 1.0)
        cmax = norm.max(axis=1)
        cmin = norm.min(axis=1)
        delta = cmax - cmin
        sat = np.where(cmax > 0, delta / np.where(cmax > 0, cmax, 1.0), 0.0) * 100.0
        val = cmax * 100.0
        return sat, val

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8))
    fig.patch.set_facecolor("white")

    # Panel 1: Foto original con el recuadro ROI y divisiones de los 3 submuestreos
    w, h = img.size
    ax1.imshow(img)
    rx1, ry1, rx2, ry2 = detect_garment_roi_box(img)
    rect = patches.Rectangle(
        (rx1, ry1),
        rx2 - rx1,
        ry2 - ry1,
        linewidth=2.2,
        edgecolor="#00C853",
        facecolor="none",
        linestyle="--",
    )
    ax1.add_patch(rect)
    roi_h = ry2 - ry1
    for frac in (0.35, 0.65):
        y_line = ry1 + roi_h * frac
        ax1.plot([rx1, rx2], [y_line, y_line], color="#FFB300", linestyle=":", linewidth=1.6)
    ax1.set_title("1. ROI + 3 submuestreos (Sup / Med / Inf)", fontsize=10, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Dispersión 2D (Saturación vs Brillo)
    pix_s, pix_v = _to_sv(plot_pixels)
    ax2.scatter(
        pix_s,
        pix_v,
        c=np.clip(plot_pixels / 255.0, 0.0, 1.0),
        s=14,
        alpha=0.45,
        edgecolors="none",
    )
    cent_s, cent_v = _to_sv(analysis.centers)
    for i, center in enumerate(analysis.centers):
        is_winner = i == analysis.dominant_idx
        ax2.scatter(
            [cent_s[i]],
            [cent_v[i]],
            c=[np.clip(center / 255.0, 0.0, 1.0)],
            s=300 if is_winner else 170,
            marker="*" if is_winner else "o",
            edgecolors="#FFB300" if is_winner else "#222222",
            linewidths=2.2 if is_winner else 1.4,
            zorder=5,
            label=f"C{i} {'★ Ganador' if is_winner else ''}",
        )
    ax2.set_xlim(-5, 105)
    ax2.set_ylim(-5, 105)
    ax2.set_xlabel("Saturación de color (%)")
    ax2.set_ylabel("Brillo / Luminosidad (%)")
    ax2.set_title("2. Submuestreo 2D + Centroides", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8, frameon=True)

    # Panel 3: Paleta consolidada ordenada por porcentaje de píxeles
    paleta = list(reversed(analysis.color_info.paleta))
    pcts = [swatch.porcentaje for swatch in paleta]
    bar_colors = [np.clip(np.array(swatch.rgb) / 255.0, 0.0, 1.0) for swatch in paleta]
    bar_labels: List[str] = []
    for idx_sw, swatch in enumerate(paleta):
        tag = " ★" if idx_sw == len(paleta) - 1 else ""
        bar_labels.append(f"{swatch.nombre_aproximado}\n{swatch.hex}{tag}")

    bars = ax3.barh(bar_labels, pcts, color=bar_colors, edgecolor="#222222", linewidth=1.2)
    for bar, pct in zip(bars, pcts):
        ax3.text(
            bar.get_width() + 1.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_xlim(0, 112)
    ax3.set_xlabel("% de píxeles de la prenda")
    ax3.set_title(
        f"3. Paleta CV — Dom: {analysis.color_info.nombre_aproximado} ({analysis.color_info.hex})",
        fontsize=10,
        fontweight="bold",
    )
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


if __name__ == "__main__":
    import argparse
    from src.ingestion import build_sku_from_filename, discover_images, ingest_image

    parser = argparse.ArgumentParser(description="Análisis determinista de color y calidad (K-Means + HSV)")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input"),
        help="Ruta a una imagen o carpeta de imágenes (default: data/input)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Guarda gráficos de dispersión RGB de los clústeres en data/output/",
    )
    args = parser.parse_args()

    out_dir = Path("data/output")
    images = discover_images(args.input)
    print(f"Análisis CV (Paleta K-Means + Calidad) sobre {len(images)} imágenes\n")
    for img_path in images:
        sku = build_sku_from_filename(img_path)
        ingested = ingest_image(img_path)
        analysis = analyze_color_clusters(ingested.image)
        quality = analyze_image_quality(ingested.image, original_size=ingested.original_size, analysis=analysis)
        color = analysis.color_info
        paleta_txt = ", ".join(f"{s.nombre_aproximado} {s.hex} ({s.porcentaje}%)" for s in color.paleta)
        print(
            f"[{sku}] {img_path.name}\n"
            f"  Paleta CV : {paleta_txt}\n"
            f"  Calidad CV: {quality.nivel_calidad} | {quality.resolucion} ({quality.relacion_aspecto}) | "
            f"Nitidez={quality.nitidez_score} | Brillo={quality.brillo_promedio}% | Fondo limpio={quality.fondo_uniforme}"
        )
        if args.plot:
            chart = plot_color_clusters(
                img=ingested.image,
                analysis=analysis,
                title=f"{sku} — {img_path.name}",
                output_path=out_dir / f"clusters_{sku.lower()}.png",
            )
            print(f"  Gráfico   : {chart}")
        print()
