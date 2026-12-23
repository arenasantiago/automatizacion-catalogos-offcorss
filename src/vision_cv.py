"""Módulo 2: Visión determinista para extracción de color dominante (K-Means + HSV)."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from src.schemas import ColorInfo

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
    "Morado": (110, 55, 145),
    "Lila": (185, 150, 210),
}


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convierte una tupla RGB a código hexadecimal estándar (#RRGGBB)."""
    r, g, b = rgb
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb_to_spanish_color_name(rgb: Tuple[int, int, int]) -> str:
    """Asigna un nombre comercial en español al color RGB combinando reglas HSV y paleta."""
    r, g, b = rgb
    _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

    # Reglas directas para tonos acromáticos (negro, blanco, grises)
    # Distinguir negro puro de tonos muy oscuros pero saturados (ej. azul marino o vinotinto)
    if v < 0.10 or (v < 0.18 and s < 0.25):
        return "Negro"
    if s < 0.12:
        if v > 0.90:
            return "Blanco"
        if v > 0.72:
            return "Gris claro"
        if v > 0.38:
            return "Gris"
        return "Gris oscuro"

    # Para tonos cromáticos, buscar el vecino más cercano en la paleta cromática
    target = np.array([r, g, b], dtype=np.float32)
    best_name = "Desconocido"
    best_dist = float("inf")
    for name, ref_rgb in CHROMATIC_COLORS.items():
        dist = float(np.linalg.norm(target - np.array(ref_rgb, dtype=np.float32)))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _estimate_background_rgb(arr: np.ndarray) -> np.ndarray:
    """Estima el color de fondo de estudio usando la mediana de los bordes de la imagen."""
    h, w, _ = arr.shape
    margin_y = max(4, int(h * 0.06))
    margin_x = max(4, int(w * 0.06))

    border_pixels = np.concatenate(
        [
            arr[:margin_y, :, :].reshape(-1, 3),
            arr[-margin_y:, :, :].reshape(-1, 3),
            arr[:, :margin_x, :].reshape(-1, 3),
            arr[:, -margin_x:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border_pixels, axis=0).astype(np.float32)


@dataclass
class ClusterAnalysis:
    """Resultado detallado del submuestreo y clustering K-Means para inspección/gráficas."""

    color_info: ColorInfo
    bg_rgb: Tuple[int, int, int]
    sample_pixels: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    dominant_idx: int


def analyze_color_clusters(
    img: Image.Image,
    n_clusters: int = 3,
    bg_distance_threshold: float = 28.0,
    max_samples: int = 10_000,
) -> ClusterAnalysis:
    """Ejecuta el recorte central, filtrado de fondo, submuestreo y K-Means devolviendo todo el detalle."""
    rgb_img = img.convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = arr.shape

    bg_rgb = _estimate_background_rgb(arr)

    # Región central enfocada en la prenda (evita bordes, rostro y calzado en fotos con modelo)
    y1, y2 = int(h * 0.20), int(h * 0.85)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    roi = arr[y1:y2, x1:x2, :].reshape(-1, 3).astype(np.float32)

    # Filtrar fondo estimado + blancos puros de estudio
    dist_to_bg = np.linalg.norm(roi - bg_rgb, axis=1)
    is_pure_white = (roi[:, 0] > 240) & (roi[:, 1] > 240) & (roi[:, 2] > 240)
    fg_mask = (dist_to_bg > bg_distance_threshold) & (~is_pure_white)
    fg_pixels = roi[fg_mask]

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
    )
    return ClusterAnalysis(
        color_info=color_info,
        bg_rgb=(int(round(bg_rgb[0])), int(round(bg_rgb[1])), int(round(bg_rgb[2]))),
        sample_pixels=fg_pixels,
        labels=labels,
        centers=kmeans.cluster_centers_,
        counts=counts,
        dominant_idx=dominant_idx,
    )


def extract_dominant_color(
    img: Image.Image,
    n_clusters: int = 3,
    bg_distance_threshold: float = 28.0,
    max_samples: int = 10_000,
) -> ColorInfo:
    """Extrae el color dominante real de la prenda mediante K-Means sobre la región central."""
    return analyze_color_clusters(
        img=img,
        n_clusters=n_clusters,
        bg_distance_threshold=bg_distance_threshold,
        max_samples=max_samples,
    ).color_info


def plot_color_clusters(
    img: Image.Image,
    analysis: ClusterAnalysis,
    title: str,
    output_path: str | Path,
    max_plot_points: int = 2_000,
) -> Path:
    """Genera un panel 2D limpio: (1) Foto + zona ROI, (2) Dispersión 2D HSV, (3) Clústeres."""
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

    # Panel 1: Foto original con el recuadro ROI que analizó K-Means
    w, h = img.size
    ax1.imshow(img)
    rect = patches.Rectangle(
        (w * 0.15, h * 0.20),
        w * 0.70,
        h * 0.65,
        linewidth=2.2,
        edgecolor="#00C853",
        facecolor="none",
        linestyle="--",
    )
    ax1.add_patch(rect)
    ax1.set_title("1. Zona central analizada (ROI)", fontsize=10, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Dispersión 2D (Saturación vs Brillo) — mucho más legible que 3D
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

    # Panel 3: Porcentaje de píxeles por clúster (horizontal para lectura rápida)
    total = float(analysis.counts.sum())
    order = np.argsort(analysis.counts)
    pcts = [(analysis.counts[i] / total) * 100.0 for i in order]
    bar_colors = [np.clip(analysis.centers[i] / 255.0, 0.0, 1.0) for i in order]
    bar_labels: List[str] = []
    for i in order:
        center = analysis.centers[i]
        rgb = (int(round(center[0])), int(round(center[1])), int(round(center[2])))
        tag = " ★" if i == analysis.dominant_idx else ""
        bar_labels.append(f"C{i}: {rgb_to_spanish_color_name(rgb)}\n{rgb_to_hex(rgb)}{tag}")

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
        f"3. Ganador: {analysis.color_info.nombre_aproximado} ({analysis.color_info.hex})",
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
    from src.ingestion import ingest_image, load_metadata

    parser = argparse.ArgumentParser(description="Análisis determinista de color (K-Means + HSV)")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Guarda gráficos de dispersión RGB de los clústeres en data/output/",
    )
    args = parser.parse_args()

    base_dir = Path("data/input")
    out_dir = Path("data/output")
    productos = load_metadata(base_dir / "metadata_input.json")
    print(f"Análisis CV (K-Means + HSV) sobre {len(productos)} productos\n")
    for producto in productos:
        ingested = ingest_image(base_dir / producto.image_file)
        analysis = analyze_color_clusters(ingested.image)
        color = analysis.color_info
        print(
            f"[{producto.sku}] {producto.image_file}\n"
            f"  Resize:   {ingested.original_size} -> {ingested.resized_size}\n"
            f"  Color CV: {color.nombre_aproximado} ({color.hex}) RGB={color.rgb}\n"
            f"  Metadata: {producto.color_base}"
        )
        if args.plot:
            chart = plot_color_clusters(
                img=ingested.image,
                analysis=analysis,
                title=f"{producto.sku} — {producto.image_file}",
                output_path=out_dir / f"clusters_{producto.sku.lower()}.png",
            )
            print(f"  Gráfico:  {chart}")
        print()
