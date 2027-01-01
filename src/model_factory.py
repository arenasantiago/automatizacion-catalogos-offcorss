"""Módulo 8: Fábrica de modelos derivados en Ollama (capa virtual sobre modelo base).

Permite clonar/derivar modelos personalizados a partir de un modelo existente (ej. `qwen2.5vl:3b`)
mediante `Modelfile` / `/api/create` de Ollama **sin modificar nunca el modelo original** y
reutilizando sus pesos en disco (sin duplicar los ~3.2 GB).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import requests
from pydantic import BaseModel, Field

from src.vlm_inference import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, SYSTEM_PROMPT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_CONFIG_DIR = PROJECT_ROOT / "models_config"

# Modelos base protegidos que nunca deben eliminarse desde la herramienta
PROTECTED_BASE_MODELS = {"qwen2.5vl:3b", "qwen2.5vl:7b", "llama3.2-vision:11b"}


class DerivedModelConfig(BaseModel):
    """Configuración de una instancia derivada creada encima de un modelo base en Ollama."""

    name: str = Field(..., min_length=3, description="Nombre del modelo derivado (ej. offcorss-vision:latest)")
    base_model: str = Field(default=DEFAULT_MODEL, description="Modelo original intacto del que se hereda")
    description: str = Field(default="", description="Propósito de esta instancia derivada")
    temperature: float = Field(default=0.05, ge=0.0, le=1.5)
    top_p: float = Field(default=0.85, ge=0.1, le=1.0)
    top_k: int = Field(default=20, ge=1, le=100)
    repeat_penalty: float = Field(default=1.15, ge=0.8, le=2.0)
    num_ctx: int = Field(default=4096, ge=1024, le=16384)
    num_predict: int = Field(default=900, ge=256, le=4096)
    system_prompt: str = Field(default=SYSTEM_PROMPT)


AUDITOR_SYSTEM_DEFAULT = (
    "Eres un auditor visual ultra-estricto de catálogo digital OFFCORSS.\n"
    "Tu especialidad es inspeccionar la fotografía de la prenda con máxima fidelidad "
    "y contrastarla contra metadata ERP para detectar discrepancias reales antes de publicar.\n"
    "Prioriza siempre la evidencia visual directa de la imagen y la paleta cromática CV.\n"
    "Responde únicamente JSON válido y compacto en español."
)


PRESET_DERIVED_MODELS: Dict[str, DerivedModelConfig] = {
    "offcorss-vision:latest": DerivedModelConfig(
        name="offcorss-vision:latest",
        base_model=DEFAULT_MODEL,
        description=(
            "Instancia derivada afinada para extracción visual precisa de prendas OFFCORSS "
            "(baja temperatura, penalización de repetición y foco en detalles de imagen)."
        ),
        temperature=0.05,
        top_p=0.85,
        top_k=20,
        repeat_penalty=1.15,
        num_ctx=4096,
        num_predict=900,
        system_prompt=SYSTEM_PROMPT,
    ),
    "offcorss-auditor:latest": DerivedModelConfig(
        name="offcorss-auditor:latest",
        base_model=DEFAULT_MODEL,
        description=(
            "Instancia derivada ultra-determinista para auditar metadata ERP frente a la imagen "
            "y detectar inconsistencias para revisión humana."
        ),
        temperature=0.02,
        top_p=0.80,
        top_k=15,
        repeat_penalty=1.10,
        num_ctx=3072,
        num_predict=1000,
        system_prompt=AUDITOR_SYSTEM_DEFAULT,
    ),
}


def render_modelfile(config: DerivedModelConfig) -> str:
    """Genera el contenido exacto de un Modelfile de Ollama sin alterar el modelo original."""
    safe_system = config.system_prompt.replace('"""', "'''").strip()
    lines = [
        f"FROM {config.base_model}",
        "",
        f"PARAMETER temperature {config.temperature}",
        f"PARAMETER top_p {config.top_p}",
        f"PARAMETER top_k {config.top_k}",
        f"PARAMETER repeat_penalty {config.repeat_penalty}",
        f"PARAMETER num_ctx {config.num_ctx}",
        f"PARAMETER num_predict {config.num_predict}",
        "",
        'SYSTEM """',
        safe_system,
        '"""',
        "",
    ]
    return "\n".join(lines)


def save_modelfile(config: DerivedModelConfig, output_dir: Path = MODELS_CONFIG_DIR) -> Path:
    """Guarda el Modelfile en disco para trazabilidad y versionamiento en Git."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = config.name.split(":")[0].replace("/", "-").replace(" ", "-").lower()
    path = output_dir / f"Modelfile.{slug}"
    path.write_text(render_modelfile(config), encoding="utf-8")
    return path


def _find_ollama_cli() -> Optional[str]:
    """Localiza el ejecutable `ollama` en PATH o en la ruta estándar de instalación Windows."""
    found = shutil.which("ollama")
    if found:
        return found
    win_default = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
    if win_default.is_file():
        return str(win_default)
    return None


def create_derived_model(
    config: DerivedModelConfig,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    save_to_disk: bool = True,
    timeout: int = 120,
) -> Dict[str, object]:
    """Crea un modelo derivado en Ollama encima de `config.base_model` sin modificar el original."""
    if config.name.strip().lower() == config.base_model.strip().lower():
        raise ValueError(
            "El nombre del modelo derivado debe ser diferente al modelo original "
            f"('{config.base_model}') para no sobrescribirlo."
        )

    modelfile_path: Optional[Path] = None
    if save_to_disk:
        modelfile_path = save_modelfile(config)

    endpoint = f"{ollama_url.rstrip('/')}/api/create"
    payload = {
        "model": config.name,
        "from": config.base_model,
        "system": config.system_prompt,
        "parameters": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "repeat_penalty": config.repeat_penalty,
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
        },
        "stream": False,
    }

    api_error: Optional[str] = None
    try:
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        if resp.ok:
            return {
                "model": config.name,
                "base_model": config.base_model,
                "method": "ollama_api",
                "status": resp.json().get("status", "success"),
                "modelfile_path": str(modelfile_path) if modelfile_path else None,
            }
        api_error = f"HTTP {resp.status_code}: {resp.text.strip()[:300]}"
    except requests.RequestException as exc:
        api_error = str(exc)

    # Fallback a `ollama create <name> -f Modelfile` si la API difiere de versión
    ollama_bin = _find_ollama_cli()
    if ollama_bin:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mf = Path(tmp_dir) / "Modelfile"
            mf.write_text(render_modelfile(config), encoding="utf-8")
            proc = subprocess.run(
                [ollama_bin, "create", config.name, "-f", str(mf)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            if proc.returncode == 0:
                return {
                    "model": config.name,
                    "base_model": config.base_model,
                    "method": "ollama_cli",
                    "status": "success",
                    "modelfile_path": str(modelfile_path) if modelfile_path else None,
                }
            raise RuntimeError(
                f"Falló la creación por API ({api_error}) y por CLI: {proc.stderr or proc.stdout}"
            )

    raise RuntimeError(f"No se pudo crear el modelo derivado '{config.name}': {api_error}")


def list_detailed_ollama_models(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 5,
) -> List[Dict[str, object]]:
    """Devuelve información detallada de todos los modelos instalados en Ollama (base y derivados)."""
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        raw_models = resp.json().get("models", [])
    except requests.RequestException:
        return []

    detailed: List[Dict[str, object]] = []
    for item in raw_models:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        details = item.get("details") or {}
        size_bytes = int(item.get("size") or 0)
        digest = str(item.get("digest") or "")
        modified = str(item.get("modified_at") or "")
        modified_short = modified[:19].replace("T", " ") if modified else "—"
        is_base = name.lower() in PROTECTED_BASE_MODELS
        detailed.append(
            {
                "name": name,
                "tipo": "Base original" if is_base else "Derivado creado",
                "is_base": is_base,
                "size_gb": round(size_bytes / (1024 ** 3), 2) if size_bytes else 0.0,
                "digest_short": digest[:12] if digest else "—",
                "modified_at": modified_short,
                "family": str(details.get("family") or "—"),
                "parameter_size": str(details.get("parameter_size") or "—"),
                "quantization": str(details.get("quantization_level") or "—"),
            }
        )

    detailed.sort(key=lambda m: (bool(m["is_base"]), str(m["name"])))
    return detailed


def list_saved_modelfiles(models_dir: Path = MODELS_CONFIG_DIR) -> List[Dict[str, str]]:
    """Lista los archivos `Modelfile.*` generados y guardados en el proyecto (`models_config/`)."""
    if not models_dir.is_dir():
        return []

    items: List[Dict[str, str]] = []
    for path in sorted(models_dir.glob("Modelfile*")):
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        base_model = "—"
        params: List[str] = []
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.upper().startswith("FROM "):
                base_model = stripped[5:].strip()
            elif stripped.upper().startswith("PARAMETER "):
                params.append(stripped[10:].strip())
        items.append(
            {
                "filename": path.name,
                "path": str(path),
                "base_model": base_model,
                "parameters_summary": ", ".join(params) or "Por defecto",
                "content": content,
            }
        )
    return items


def delete_derived_model(
    model_name: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 30,
) -> bool:
    """Elimina un modelo derivado en Ollama protegiendo siempre los modelos base originales."""
    if model_name.strip().lower() in PROTECTED_BASE_MODELS:
        raise ValueError(
            f"El modelo original '{model_name}' está protegido y no puede eliminarse desde aquí."
        )
    resp = requests.delete(
        f"{ollama_url.rstrip('/')}/api/delete",
        json={"model": model_name},
        timeout=timeout,
    )
    return resp.ok
