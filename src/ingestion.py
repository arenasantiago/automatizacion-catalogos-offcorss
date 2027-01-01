"""Módulo 1: Ingesta, descubrimiento de imágenes, validación y normalización RGB."""

from __future__ import annotations

import base64
import io
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from src.schemas import ProductInputMetadata

SUPPORTED_EXTENSIONS = {".webp", ".jpg", ".jpeg", ".png"}
DEFAULT_MAX_SIZE = 768
MIN_DIMENSION = 64


@dataclass
class IngestedImage:
    """Resultado normalizado de la ingesta de una imagen de prenda."""

    path: Path
    original_size: Tuple[int, int]
    resized_size: Tuple[int, int]
    format_original: str
    image: Image.Image
    base64_str: str


def _normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Convierte cualquier modo (RGBA, LA, P, L) a RGB sobre fondo blanco."""
    if img.mode == "RGB":
        return img

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background

    return img.convert("RGB")


def resize_preserving_aspect(img: Image.Image, max_size: int = DEFAULT_MAX_SIZE) -> Image.Image:
    """Redimensiona la imagen si algún lado supera `max_size`, sin distorsionar proporción."""
    width, height = img.size
    if max(width, height) <= max_size:
        return img.copy()

    scale = max_size / float(max(width, height))
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


# Alias públicos y compatibles
normalize_to_rgb = _normalize_to_rgb
_resize_preserving_aspect = resize_preserving_aspect


def encode_image_to_base64(img: Image.Image, quality: int = 90) -> str:
    """Codifica una imagen PIL RGB a Base64 (JPEG) lista para inferencia local en Ollama."""
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ingest_image(
    image_path: str | Path,
    max_size: int = DEFAULT_MAX_SIZE,
    min_dimension: int = MIN_DIMENSION,
    encode_base64: bool = True,
) -> IngestedImage:
    """Valida, normaliza a RGB, redimensiona (máx. 768px) y opcionalmente codifica en Base64."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Formato no soportado '{path.suffix}' en {path.name}. "
            f"Formatos válidos: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        with Image.open(path) as raw_img:
            raw_img.load()
            original_size = raw_img.size
            format_original = raw_img.format or path.suffix.lstrip(".").upper()

            if min(original_size) < min_dimension:
                raise ValueError(
                    f"Resolución insuficiente en {path.name}: {original_size}. "
                    f"Mínimo requerido: {min_dimension}px por lado."
                )

            rgb_img = normalize_to_rgb(raw_img)
            resized_img = resize_preserving_aspect(rgb_img, max_size=max_size)
    except UnidentifiedImageError as exc:
        raise ValueError(f"El archivo no es una imagen válida o está corrupto: {path}") from exc

    b64 = encode_image_to_base64(resized_img) if encode_base64 else ""
    return IngestedImage(
        path=path,
        original_size=original_size,
        resized_size=resized_img.size,
        format_original=format_original,
        image=resized_img,
        base64_str=b64,
    )


def build_sku_from_filename(image_path: str | Path, prefix: str = "FOTO") -> str:
    """Genera un identificador SKU limpio a partir del nombre de archivo de la foto."""
    stem = Path(image_path).stem
    normalized = unicodedata.normalize("NFKD", stem)
    ascii_only = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_only).strip("-").upper()
    slug = slug or "PRENDA"
    return f"{prefix}-{slug}" if prefix else slug


def build_photo_only_metadata(
    image_path: str | Path,
    sku: Optional[str] = None,
) -> ProductInputMetadata:
    """Construye una entrada mínima solo con foto (sin campos de metadata ERP)."""
    path = Path(image_path)
    return ProductInputMetadata(
        sku=(sku.strip() if sku and sku.strip() else build_sku_from_filename(path)),
        image_file=path.name,
    )


def discover_images(source: str | Path) -> List[Path]:
    """Descubre una imagen individual o todas las imágenes soportadas en una carpeta."""
    path = Path(source)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Formato no soportado '{path.suffix}' en {path.name}. "
                f"Formatos válidos: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        return [path]

    if path.is_dir():
        images = sorted(
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(
                f"No se encontraron imágenes soportadas {sorted(SUPPORTED_EXTENSIONS)} en {path}."
            )
        return images

    raise FileNotFoundError(f"No se encontró la ruta de imagen o carpeta: {path}")


def load_metadata(metadata_path: str | Path) -> List[ProductInputMetadata]:
    """Carga y valida `metadata_input.json` contra el esquema `ProductInputMetadata`."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de metadata: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError("El archivo metadata_input.json debe contener una lista de productos.")

    return [ProductInputMetadata(**item) for item in raw_data]


if __name__ == "__main__":
    base_dir = Path("data/input")
    images = discover_images(base_dir)
    print(f"Imágenes descubiertas en {base_dir}: {len(images)}\n")
    for img_path in images:
        ingested = ingest_image(img_path)
        sku = build_sku_from_filename(img_path)
        print(
            f"[{sku}] {img_path.name} | "
            f"{ingested.format_original} {ingested.original_size} -> {ingested.resized_size} | "
            f"Base64: {len(ingested.base64_str)} chars"
        )
