"""Módulo 9: Detector de hardware y selector/instalador automático del modelo Ollama óptimo.

Inspecciona CPU, RAM y GPU/VRAM (Windows, macOS Apple Silicon y Linux) usando solo librería
estándar + herramientas del sistema (`nvidia-smi` cuando existe) y recomienda e instala
automáticamente el modelo multimodal local más adecuado en Ollama.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Literal, Optional, Tuple

import requests

from src.model_factory import DerivedModelConfig, create_derived_model
from src.vlm_inference import DEFAULT_OLLAMA_URL, SYSTEM_PROMPT, check_ollama_health

HardwareTier = Literal["cpu_compact", "balanced_gpu", "high_vram_gpu"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HARDWARE_CONFIG_FILE = PROJECT_ROOT / ".offcorss_model.json"


@dataclass(frozen=True)
class HardwareProfile:
    """Resumen del hardware local detectado."""

    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    gpu_name: str
    vram_gb: float
    is_apple_silicon: bool


@dataclass(frozen=True)
class ModelRecommendation:
    """Recomendación de modelo principal, respaldo y parámetros según hardware."""

    tier: HardwareTier
    base_model: str
    derived_model: str
    fallback_model: Optional[str]
    num_ctx: int
    estimated_latency: str
    reason: str
    hardware: HardwareProfile


def _detect_ram_gb() -> float:
    """Detecta la RAM física total en GB de forma multiplataforma sin dependencias externas."""
    sys_name = platform.system().lower()
    try:
        if sys_name == "windows":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 2)
        elif sys_name == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(out) / (1024 ** 3), 2)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return 8.0


def _detect_gpu_and_vram(ram_gb: float, is_apple_silicon: bool) -> Tuple[str, float]:
    """Detecta GPU dedicada (NVIDIA via nvidia-smi o Apple Silicon Unified Memory)."""
    if is_apple_silicon:
        # En Apple Silicon Metal comparte memoria unificada (~75% utilizable para inferencia)
        return ("Apple Silicon (Unified Metal)", round(ram_gb * 0.75, 1))

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                best_name = ""
                best_vram = 0.0
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        name = parts[0]
                        vram = round(float(parts[1]) / 1024.0, 2)
                        if vram > best_vram:
                            best_vram = vram
                            best_name = name
                if best_name:
                    return (best_name, best_vram)
        except Exception:
            pass

    return ("Sin GPU dedicada suficiente (CPU)", 0.0)


def detect_hardware_profile() -> HardwareProfile:
    """Inspecciona el equipo local actual."""
    os_name = platform.system()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 4
    ram_gb = _detect_ram_gb()
    is_apple_silicon = (os_name.lower() == "darwin") and ("arm" in arch.lower() or "aarch64" in arch.lower())
    gpu_name, vram_gb = _detect_gpu_and_vram(ram_gb=ram_gb, is_apple_silicon=is_apple_silicon)
    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        is_apple_silicon=is_apple_silicon,
    )


def recommend_model_for_hardware(profile: HardwareProfile) -> ModelRecommendation:
    """Selecciona el modelo multimodal Ollama óptimo según VRAM y RAM disponibles."""
    # Nivel 3: GPU dedicada alta (>= 12 GB VRAM) o Apple Silicon >= 24 GB
    if profile.vram_gb >= 12.0:
        fallback = "qwen2.5vl:32b" if profile.vram_gb >= 24.0 else None
        return ModelRecommendation(
            tier="high_vram_gpu",
            base_model="qwen2.5vl:7b",
            derived_model="offcorss-vision:latest",
            fallback_model=fallback,
            num_ctx=8192,
            estimated_latency="1 – 3 s por prenda",
            reason=(
                f"GPU de alta capacidad detectada ({profile.gpu_name}, {profile.vram_gb:.1f} GB VRAM): "
                "permite ejecutar `qwen2.5vl:7b` a máxima precisión en pocos segundos."
            ),
            hardware=profile,
        )

    # Nivel 2: GPU dedicada media (6–11.9 GB VRAM, ej. RTX 3060/4060) o Apple Silicon 16 GB
    if profile.vram_gb >= 6.0:
        return ModelRecommendation(
            tier="balanced_gpu",
            base_model="qwen2.5vl:7b",
            derived_model="offcorss-vision:latest",
            fallback_model=None,
            num_ctx=6144,
            estimated_latency="3 – 8 s por prenda",
            reason=(
                f"GPU dedicada adecuada ({profile.gpu_name}, {profile.vram_gb:.1f} GB VRAM): "
                "`qwen2.5vl:7b` cabe en VRAM con excelente equilibrio entre precisión y velocidad."
            ),
            hardware=profile,
        )

    # Nivel 1b: Sin GPU potente pero >= 16 GB RAM (puede usar 3b rápido y 7b opcional como respaldo)
    if profile.ram_gb >= 15.5:
        return ModelRecommendation(
            tier="cpu_compact",
            base_model="qwen2.5vl:3b",
            derived_model="offcorss-vision:latest",
            fallback_model="qwen2.5vl:7b",
            num_ctx=4096,
            estimated_latency="40 – 120 s por prenda (CPU)",
            reason=(
                f"Sin GPU ≥6 GB VRAM ({profile.gpu_name}), pero con {profile.ram_gb:.1f} GB RAM: "
                "se recomienda `qwen2.5vl:3b` como base ágil + `qwen2.5vl:7b` como respaldo por baja confianza."
            ),
            hardware=profile,
        )

    # Nivel 1a: Equipo compacto (CPU / <= 12 GB RAM / GPU <= 4 GB VRAM como MX130 2 GB)
    return ModelRecommendation(
        tier="cpu_compact",
        base_model="qwen2.5vl:3b",
        derived_model="offcorss-vision:latest",
        fallback_model=None,
        num_ctx=4096,
        estimated_latency="3 – 6 min por prenda (CPU)",
        reason=(
            f"Equipo compacto ({profile.ram_gb:.1f} GB RAM, {profile.gpu_name}): "
            "`qwen2.5vl:3b` (3.2 GB) + FashionCLIP en subproceso aislado evita saturación de RAM."
        ),
        hardware=profile,
    )


def pull_ollama_model(
    model_name: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    timeout: int = 1800,
) -> bool:
    """Descarga un modelo en Ollama local vía `/api/pull` (streaming de progreso)."""
    endpoint = f"{ollama_url.rstrip('/')}/api/pull"
    try:
        with requests.post(
            endpoint,
            json={"model": model_name, "stream": True},
            stream=True,
            timeout=timeout,
        ) as resp:
            if not resp.ok:
                return False
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    evt = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                status = str(evt.get("status", ""))
                total = float(evt.get("total") or 0.0)
                completed = float(evt.get("completed") or 0.0)
                pct = (completed / total) if total > 0 else 0.0
                if progress_callback is not None:
                    progress_callback(status, min(1.0, max(0.0, pct)))
                if evt.get("error"):
                    return False
        return check_ollama_health(ollama_url=ollama_url, model=model_name)
    except requests.RequestException:
        return False


def save_active_hardware_recommendation(
    recommendation: ModelRecommendation,
    config_path: Path = HARDWARE_CONFIG_FILE,
) -> Path:
    """Guarda el perfil y modelo activo elegido para el equipo actual."""
    payload = {
        "tier": recommendation.tier,
        "base_model": recommendation.base_model,
        "derived_model": recommendation.derived_model,
        "fallback_model": recommendation.fallback_model,
        "num_ctx": recommendation.num_ctx,
        "estimated_latency": recommendation.estimated_latency,
        "reason": recommendation.reason,
        "hardware": asdict(recommendation.hardware),
    }
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return config_path


def load_active_hardware_config(
    config_path: Path = HARDWARE_CONFIG_FILE,
) -> Optional[Dict[str, object]]:
    """Lee `.offcorss_model.json` si existe y es válido; devuelve None en caso contrario."""
    if not config_path.is_file():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def resolve_active_ollama_model(
    fallback_default: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    config_path: Path = HARDWARE_CONFIG_FILE,
) -> Tuple[str, Optional[str]]:
    """Resuelve (modelo_activo, fallback_model) priorizando `.offcorss_model.json` si existe."""
    cfg = load_active_hardware_config(config_path=config_path)
    candidates: list[str] = []
    fb: Optional[str] = None
    if cfg:
        for key in ("derived_model", "base_model"):
            val = str(cfg.get(key) or "").strip()
            if val and val not in candidates:
                candidates.append(val)
        raw_fb = str(cfg.get("fallback_model") or "").strip()
        fb = raw_fb or None

    if fallback_default and fallback_default not in candidates:
        candidates.append(fallback_default)

    for cand in candidates:
        if check_ollama_health(ollama_url=ollama_url, model=cand):
            return cand, fb
    return (candidates[0] if candidates else fallback_default), fb


def install_recommended_model(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    include_fallback: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, object]:
    """Detecta hardware, descarga el modelo óptimo en Ollama si falta y crea `offcorss-vision:latest`."""
    profile = detect_hardware_profile()
    rec = recommend_model_for_hardware(profile)

    already_installed = check_ollama_health(ollama_url=ollama_url, model=rec.base_model)
    if not already_installed:
        ok = pull_ollama_model(
            model_name=rec.base_model,
            ollama_url=ollama_url,
            progress_callback=progress_callback,
        )
        if not ok:
            raise RuntimeError(
                f"No se pudo descargar '{rec.base_model}' en Ollama ({ollama_url}). "
                "Verifica que `ollama serve` esté corriendo y tengas conexión a internet."
            )

    fallback_installed = False
    if include_fallback and rec.fallback_model:
        if not check_ollama_health(ollama_url=ollama_url, model=rec.fallback_model):
            fallback_installed = pull_ollama_model(
                model_name=rec.fallback_model,
                ollama_url=ollama_url,
                progress_callback=progress_callback,
            )
        else:
            fallback_installed = True

    derived_cfg = DerivedModelConfig(
        name=rec.derived_model,
        base_model=rec.base_model,
        description=f"Instancia OFFCORSS auto-calibrada para perfil {rec.tier} ({rec.base_model}).",
        temperature=0.05,
        top_p=0.85,
        top_k=20,
        repeat_penalty=1.15,
        num_ctx=rec.num_ctx,
        num_predict=900,
        system_prompt=SYSTEM_PROMPT,
    )
    derived_result = create_derived_model(derived_cfg, ollama_url=ollama_url, save_to_disk=True)
    cfg_path = save_active_hardware_recommendation(rec)

    return {
        "recommendation": rec,
        "base_already_installed": already_installed,
        "fallback_installed": fallback_installed,
        "derived_result": derived_result,
        "config_path": str(cfg_path),
    }
