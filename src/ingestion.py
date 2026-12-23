"""Módulo 1: Ingesta, validación y normalización de imágenes de producto."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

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


def _resize_preserving_aspect(img: Image.Image, max_size: int = DEFAULT_MAX_SIZE) -> Image.Image:
    """Redimensiona la imagen si algún lado supera `max_size`, sin distorsionar proporción."""
    width, height = img.size
    if max(width, height) <= max_size:
        return img.copy()

    scale = max_size / float(max(width, height))
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def encode_image_to_base64(img: Image.Image, quality: int = 90) -> str:
    """Codifica una imagen PIL RGB a Base64 (JPEG) lista para inferencia local en Ollama."""
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ingest_image(
    image_path: str | Path,
    max_size: int = DEFAULT_MAX_SIZE,
    min_dimension: int = MIN_DIMENSION,
) -> IngestedImage:
    """Valida, normaliza a RGB, redimensiona (máx. 768px) y codifica en Base64 una imagen."""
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

            rgb_img = _normalize_to_rgb(raw_img)
            resized_img = _resize_preserving_aspect(rgb_img, max_size=max_size)
    except UnidentifiedImageError as exc:
        raise ValueError(f"El archivo no es una imagen válida o está corrupto: {path}") from exc

    b64 = encode_image_to_base64(resized_img)
    return IngestedImage(
        path=path,
        original_size=original_size,
        resized_size=resized_img.size,
        format_original=format_original,
        image=resized_img,
        base64_str=b64,
    )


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
    productos = load_metadata(base_dir / "metadata_input.json")
    print(f"Metadata cargada: {len(productos)} productos\n")
    for producto in productos:
        ingested = ingest_image(base_dir / producto.image_file)
        print(
            f"[{producto.sku}] {producto.image_file} | "
            f"{ingested.format_original} {ingested.original_size} -> {ingested.resized_size} | "
            f"Base64: {len(ingested.base64_str)} chars"
        )
