"""Pruebas unitarias para el selector e instalador automático de modelo según hardware."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.hardware_selector import (
    HardwareProfile,
    install_recommended_model,
    recommend_model_for_hardware,
    resolve_active_ollama_model,
    save_active_hardware_recommendation,
)


class TestHardwareSelector(unittest.TestCase):
    def test_portatil_8gb_sin_gpu_potente_elige_3b_sin_fallback(self) -> None:
        profile = HardwareProfile(
            os_name="Windows",
            arch="AMD64",
            cpu_cores=8,
            ram_gb=7.8,
            gpu_name="NVIDIA GeForce MX130",
            vram_gb=2.0,
            is_apple_silicon=False,
        )
        rec = recommend_model_for_hardware(profile)
        self.assertEqual(rec.tier, "cpu_compact")
        self.assertEqual(rec.base_model, "qwen2.5vl:3b")
        self.assertIsNone(rec.fallback_model)
        self.assertEqual(rec.num_ctx, 4096)

    def test_cpu_16gb_elige_3b_con_respaldo_7b(self) -> None:
        profile = HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            cpu_cores=16,
            ram_gb=16.0,
            gpu_name="Sin GPU dedicada suficiente (CPU)",
            vram_gb=0.0,
            is_apple_silicon=False,
        )
        rec = recommend_model_for_hardware(profile)
        self.assertEqual(rec.base_model, "qwen2.5vl:3b")
        self.assertEqual(rec.fallback_model, "qwen2.5vl:7b")

    def test_gpu_8gb_vram_elige_7b_balanced(self) -> None:
        profile = HardwareProfile(
            os_name="Windows",
            arch="AMD64",
            cpu_cores=12,
            ram_gb=16.0,
            gpu_name="NVIDIA GeForce RTX 4060",
            vram_gb=8.0,
            is_apple_silicon=False,
        )
        rec = recommend_model_for_hardware(profile)
        self.assertEqual(rec.tier, "balanced_gpu")
        self.assertEqual(rec.base_model, "qwen2.5vl:7b")
        self.assertEqual(rec.num_ctx, 6144)

    def test_gpu_24gb_vram_elige_7b_y_fallback_32b(self) -> None:
        profile = HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            cpu_cores=24,
            ram_gb=64.0,
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_gb=24.0,
            is_apple_silicon=False,
        )
        rec = recommend_model_for_hardware(profile)
        self.assertEqual(rec.tier, "high_vram_gpu")
        self.assertEqual(rec.base_model, "qwen2.5vl:7b")
        self.assertEqual(rec.fallback_model, "qwen2.5vl:32b")
        self.assertEqual(rec.num_ctx, 8192)

    def test_install_recommended_model_descarga_si_falta_y_crea_derivado(self) -> None:
        fake_hw = HardwareProfile(
            os_name="Windows",
            arch="AMD64",
            cpu_cores=12,
            ram_gb=16.0,
            gpu_name="NVIDIA GeForce RTX 4060",
            vram_gb=8.0,
            is_apple_silicon=False,
        )
        with (
            patch("src.hardware_selector.detect_hardware_profile", return_value=fake_hw),
            patch("src.hardware_selector.check_ollama_health", return_value=False),
            patch("src.hardware_selector.pull_ollama_model", return_value=True) as mock_pull,
            patch(
                "src.hardware_selector.create_derived_model",
                return_value={"model": "offcorss-vision:latest", "status": "success"},
            ) as mock_create,
            patch("src.hardware_selector.save_active_hardware_recommendation", return_value=".offcorss_model.json"),
        ):
            res = install_recommended_model()

        mock_pull.assert_called_once()
        mock_create.assert_called_once()
        self.assertEqual(res["recommendation"].base_model, "qwen2.5vl:7b")
        self.assertFalse(res["base_already_installed"])

    def test_resolve_active_ollama_model_lee_config_hardware_en_gpu(self) -> None:
        gpu_hw = HardwareProfile(
            os_name="Windows",
            arch="AMD64",
            cpu_cores=12,
            ram_gb=16.0,
            gpu_name="NVIDIA GeForce RTX 4060",
            vram_gb=8.0,
            is_apple_silicon=False,
        )
        rec = recommend_model_for_hardware(gpu_hw)
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / ".offcorss_model.json"
            save_active_hardware_recommendation(rec, config_path=cfg_path)
            with patch(
                "src.hardware_selector.check_ollama_health",
                side_effect=lambda ollama_url, model: model in {"offcorss-vision:latest", "qwen2.5vl:7b"},
            ):
                active, fb = resolve_active_ollama_model(
                    fallback_default="qwen2.5vl:3b",
                    config_path=cfg_path,
                )
        self.assertEqual(active, "offcorss-vision:latest")
        self.assertIsNone(fb)


if __name__ == "__main__":
    unittest.main()
