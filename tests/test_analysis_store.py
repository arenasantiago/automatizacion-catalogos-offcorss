"""Pruebas de persistencia local de imágenes analizadas y transición segura de pasos en app.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis_store import (
    delete_analyzed_item,
    load_analyzed_items,
    save_analyzed_item,
)
from src.schemas import (
    AutoReviewReport,
    CatalogCopy,
    ColorInfo,
    ColorSwatch,
    EnrichedMetadata,
    PipelineOutput,
    ValidationResult,
)


def _sample_output(sku: str, image_file: str, title: str) -> PipelineOutput:
    color = ColorInfo(
        hex="#141114",
        nombre_aproximado="Negro",
        rgb=[20, 17, 20],
        porcentaje_dominante=68.0,
        paleta=[ColorSwatch(hex="#141114", nombre_aproximado="Negro", rgb=[20, 17, 20], porcentaje=68.0)],
    )
    return PipelineOutput(
        sku=sku,
        image_file=image_file,
        color_cv=color,
        catalogo=CatalogCopy(
            nombre_comercial=title,
            descripcion_corta="Prenda infantil de algodón suave.",
            atributos_destacados=["Algodón", "Cómoda"],
            bullets=["Diseño infantil"],
            palabras_clave_seo=["moda infantil", "offcorss"],
        ),
        metadata_enriquecida=EnrichedMetadata(
            tipo_prenda="Camisa polo",
            linea="Superiores",
            genero_sugerido="Niño",
            rango_edad_sugerido="2-7 años",
            tipo_manga="manga corta",
            estilo="Clásico",
            ocasion_de_uso="Casual",
            temporada="Todo el año",
            color_dominante="Negro",
            sugerencia_combinacion="Jean clásico",
        ),
        validacion=ValidationResult(
            estado="SIN_METADATA",
            requiere_revision_humana=False,
            resumen="Solo foto.",
        ),
        revision_automatica=AutoReviewReport(
            requiere_revision=False,
            nivel_alerta="OK",
            resumen_alerta="Sin inconsistencias detectadas.",
            errores_detectados=[],
            modelo_usado="qwen2.5vl:3b",
            tiempo_verificacion_seg=1.0,
        ),
        modelo_usado="qwen2.5vl:3b",
        tiempo_inferencia_seg=1.2,
    )


class TestAnalysisStore(unittest.TestCase):
    def test_guardar_acumular_actualizar_y_eliminar_imagenes_analizadas(self) -> None:
        sample_img = Path("data/input/imagen-camisa-polo.webp").read_bytes()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            store_dir = root / "analyzed_history"

            out1 = _sample_output("FOTO-PRENDA-1", "imagen-camisa-polo.webp", "Camisa Polo Negra Niño")
            out2 = _sample_output("FOTO-PRENDA-2", "conjunto-niñas.webp", "Conjunto Negro Niña")

            saved1 = save_analyzed_item(output=out1, image_bytes=sample_img, store_dir=store_dir)
            saved2 = save_analyzed_item(output=out2, image_bytes=sample_img, store_dir=store_dir)

            self.assertTrue(Path(saved1["saved_image_path"]).is_file())
            self.assertTrue(Path(saved2["saved_image_path"]).is_file())
            self.assertTrue((root / "catalogo_output.json").is_file())
            self.assertTrue((root / "catalogo_output.csv").is_file())

            loaded = load_analyzed_items(store_dir)
            self.assertEqual(len(loaded), 2)
            skus = [it["output"].sku for it in loaded]
            self.assertEqual(skus, ["FOTO-PRENDA-2", "FOTO-PRENDA-1"])

            # Actualizar decisión y nota de la primera sin duplicar
            save_analyzed_item(
                output=out1,
                image_bytes=sample_img,
                decision="catalogo",
                decision_note="Aprobada para integración",
                status_tag="Editado manualmente",
                store_dir=store_dir,
            )
            loaded_after = load_analyzed_items(store_dir)
            self.assertEqual(len(loaded_after), 2)
            by_sku = {it["output"].sku: it for it in loaded_after}
            self.assertEqual(by_sku["FOTO-PRENDA-1"]["decision"], "catalogo")
            self.assertEqual(by_sku["FOTO-PRENDA-1"]["decision_note"], "Aprobada para integración")
            self.assertEqual(by_sku["FOTO-PRENDA-1"]["status_tag"], "Editado manualmente")

            # Eliminar una prenda borra su archivo de imagen y su entrada
            removed = delete_analyzed_item("FOTO-PRENDA-2", store_dir=store_dir)
            self.assertTrue(removed)
            self.assertFalse(Path(saved2["saved_image_path"]).is_file())
            self.assertEqual(len(load_analyzed_items(store_dir)), 1)

    def test_app_transicion_paso1_a_paso2_sin_error_active_step(self) -> None:
        from streamlit.testing.v1 import AppTest

        sample_out = _sample_output("FOTO-CAMISA-TEST", "imagen-camisa-polo.webp", "Camisa Polo Negra Niño")
        with tempfile.TemporaryDirectory() as tmp_dir:
            store_dir = Path(tmp_dir) / "analyzed_history"
            with (
                patch("src.analysis_store.DEFAULT_STORE_DIR", store_dir),
                patch("src.vlm_inference.check_ollama_health", return_value=True),
                patch("run_pipeline.process_image", return_value=(sample_out, None)),
            ):
                app_file = Path(__file__).resolve().parent.parent / "app.py"
                at = AppTest.from_file(str(app_file), default_timeout=20)
                at.run()
                self.assertEqual(len(at.exception), 0, f"Excepción inicial: {at.exception}")

                # Seleccionar una muestra y disparar el botón de análisis
                at.multiselect[0].select("imagen-camisa-polo.webp").run()
                analyze_btns = [b for b in at.button if "Analizar prenda" in b.label]
                self.assertEqual(len(analyze_btns), 1)
                analyze_btns[0].click().run()

                # Verificar cero errores (regresión de active_step) y transición automática a Paso 2
                self.assertEqual(len(at.exception), 0, f"Excepción al analizar: {at.exception}")
                self.assertEqual(len(at.error), 0, f"Error visible al analizar: {[e.value for e in at.error]}")
                self.assertEqual(at.session_state["active_step"], "2. Metadata y revisión")

                # Verificar que la imagen quedó guardada en disco
                saved_items = load_analyzed_items(store_dir)
                self.assertEqual(len(saved_items), 1)
                self.assertEqual(saved_items[0]["output"].sku, "FOTO-CAMISA-TEST")

    def test_eliminar_ultima_prenda_limpia_salidas_consolidadas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            store_dir = out_dir / "analyzed_history"
            out1 = _sample_output("FOTO-UNICA", "body.webp", "Body Polo Único")
            save_analyzed_item(output=out1, image_bytes=b"img-1", store_dir=store_dir)
            self.assertTrue((out_dir / "catalogo_output.json").is_file())

            removed = delete_analyzed_item("FOTO-UNICA", store_dir=store_dir)
            self.assertTrue(removed)
            self.assertEqual((out_dir / "catalogo_output.json").read_text(encoding="utf-8").strip(), "[]")


if __name__ == "__main__":
    unittest.main()
