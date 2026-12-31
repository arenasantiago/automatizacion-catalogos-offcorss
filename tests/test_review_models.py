"""Pruebas unitarias e integración del doble modelo IA (Auditor Visual + Detector de Inconsistencias)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import run_pipeline as cli
from src.review_models import (
    apply_suggested_corrections,
    combine_validation_with_ai_models,
    run_automatic_error_checker,
    run_inconsistency_detector,
    run_visual_metadata_audit,
)
from src.schemas import (
    CatalogCopy,
    ColorInfo,
    ColorSwatch,
    EnrichedMetadata,
    FieldAuditCheck,
    InconsistencyItem,
    InconsistencyModelReport,
    PhotoAssessment,
    PipelineOutput,
    ProductInputMetadata,
    SuggestedCorrection,
    ValidationResult,
    VisualMetadataAudit,
)
from src.vlm_inference import VLMInferenceResult


def _mock_http_response(payload_dict: dict) -> MagicMock:
    resp = MagicMock()
    resp.ok = True
    resp.status_code = 200
    resp.text = json.dumps(payload_dict, ensure_ascii=False)
    resp.json.return_value = {
        "message": {"content": json.dumps(payload_dict, ensure_ascii=False)}
    }
    return resp


class TestReviewModels(unittest.TestCase):
    def _sample_meta(self) -> ProductInputMetadata:
        return ProductInputMetadata(
            sku="OFF-AUDIT-01",
            image_file="conjunto-niñas.webp",
            nombre_base="Vestido manga larga rosado básico",
            tipo_prenda_base="Vestido manga larga",
            es_conjunto=False,
            tipo_manga_base="manga larga",
            color_base="Rosado pastel",
            genero_base="Niña",
            rango_edad_base="8-14 años",
            linea_base="Vestidos",
            composicion_base="95% Algodón, 5% Elastano",
        )

    def _sample_color(self) -> ColorInfo:
        return ColorInfo(
            hex="#141114",
            nombre_aproximado="Negro",
            rgb=[20, 17, 20],
            porcentaje_dominante=66.3,
            paleta=[
                ColorSwatch(hex="#141114", nombre_aproximado="Negro", rgb=[20, 17, 20], porcentaje=66.3),
            ],
        )

    def test_auditor_visual_detecta_campos_inconsistentes_y_no_verificables(self) -> None:
        mock_payload = {
            "coincide_con_imagen": False,
            "confianza": 0.94,
            "campos_verificados": [
                {
                    "campo": "color_base",
                    "valor_metadata": "Rosado pastel",
                    "observado_en_imagen": "Negro",
                    "estado": "INCONSISTENTE",
                    "explicacion": "La prenda visible es negra, no rosado pastel.",
                },
                {
                    "campo": "composicion_base",
                    "valor_metadata": "95% Algodón, 5% Elastano",
                    "observado_en_imagen": "No visible en foto",
                    "estado": "NO_VERIFICABLE",
                    "explicacion": "La fibra textil no puede confirmarse visualmente.",
                },
            ],
            "resumen_visual": "La foto muestra un conjunto negro sin mangas, contradiciendo el vestido rosado del ERP.",
        }
        with patch("src.review_models.requests.post", return_value=_mock_http_response(mock_payload)):
            audit = run_visual_metadata_audit(
                image_base64="AAAA",
                metadata=self._sample_meta(),
                color_cv=self._sample_color(),
                model="qwen2.5vl:3b",
            )

        self.assertFalse(audit.coincide_con_imagen)
        self.assertEqual(audit.confianza, 0.94)
        self.assertEqual(len(audit.campos_verificados), 2)
        self.assertEqual(audit.campos_verificados[0].estado, "INCONSISTENTE")
        self.assertEqual(audit.campos_verificados[1].estado, "NO_VERIFICABLE")

    def test_detector_inconsistencias_genera_prioridad_urgente_y_acciones(self) -> None:
        visual_audit = VisualMetadataAudit(
            coincide_con_imagen=False,
            confianza=0.92,
            campos_verificados=[
                FieldAuditCheck(
                    campo="color_base",
                    valor_metadata="Rosado pastel",
                    observado_en_imagen="Negro",
                    estado="INCONSISTENTE",
                    explicacion="Color opuesto al registrado.",
                )
            ],
            resumen_visual="Discrepancia de color y tipo de prenda.",
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=2.1,
        )
        mock_judge = {
            "requiere_revision_humana": True,
            "prioridad_revision": "URGENTE",
            "inconsistencias_detectadas": [
                {
                    "campo": "color",
                    "valor_metadata": "Rosado pastel",
                    "valor_detectado": "Negro (#141114)",
                    "severidad": "ALTA",
                    "motivo": "Contradicción crítica entre ERP y foto real.",
                }
            ],
            "contradicciones_sutiles": [
                "El nombre indica 'básico' pero la prenda tiene estampado frontal tipográfico."
            ],
            "acciones_sugeridas": [
                "Confirmar si la fotografía pertenece al SKU OFF-AUDIT-01.",
                "Corregir color_base y tipo_prenda_base en ERP antes de publicar.",
            ],
            "dictamen": "Bloqueo preventivo: la fotografía no corresponde con la ficha ERP registrada.",
        }
        with patch("src.review_models.requests.post", return_value=_mock_http_response(mock_judge)):
            report = run_inconsistency_detector(
                metadata=self._sample_meta(),
                color_cv=self._sample_color(),
                visual_audit=visual_audit,
                model="qwen2.5:3b",
            )

        self.assertTrue(report.requiere_revision_humana)
        self.assertEqual(report.prioridad_revision, "URGENTE")
        self.assertEqual(len(report.contradicciones_sutiles), 1)
        self.assertEqual(len(report.acciones_sugeridas), 2)

    def test_combinador_escala_a_revisar_aunque_reglas_digan_ok(self) -> None:
        base_ok = ValidationResult(
            estado="OK",
            requiere_revision_humana=False,
            prioridad_revision="NINGUNA",
            inconsistencias=[],
            resumen="Sin alertas en reglas deterministas.",
        )
        visual_audit = VisualMetadataAudit(
            coincide_con_imagen=False,
            confianza=0.88,
            campos_verificados=[
                FieldAuditCheck(
                    campo="nombre_base",
                    valor_metadata="Camiseta básica lisa",
                    observado_en_imagen="Camiseta con estampado gráfico grande",
                    estado="INCONSISTENTE",
                    explicacion="El diseño tiene estampado visible, no es lisa.",
                )
            ],
            resumen_visual="El nombre ERP dice lisa pero la imagen muestra estampado.",
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=1.0,
        )
        judge = InconsistencyModelReport(
            requiere_revision_humana=True,
            prioridad_revision="NORMAL",
            inconsistencias_detectadas=[
                InconsistencyItem(
                    campo="nombre",
                    valor_metadata="Camiseta básica lisa",
                    valor_detectado="Camiseta estampada",
                    severidad="MEDIA",
                    motivo="Contradicción entre nombre ERP y estampado real.",
                )
            ],
            contradicciones_sutiles=["El texto 'básica lisa' induce error al comprador."],
            acciones_sugeridas=["Actualizar nombre_base eliminando la palabra 'lisa'."],
            dictamen="Conviene ajustar el nombre comercial en ERP antes de publicar.",
            modelo_usado="qwen2.5:3b",
        )

        combined = combine_validation_with_ai_models(
            rule_validation=base_ok,
            visual_audit=visual_audit,
            inconsistency_report=judge,
        )
        self.assertEqual(combined.estado, "REVISAR")
        self.assertTrue(combined.requiere_revision_humana)
        self.assertEqual(combined.prioridad_revision, "NORMAL")
        self.assertEqual(len(combined.inconsistencias), 1)
        self.assertIsNotNone(combined.auditoria_visual_ia)
        self.assertIsNotNone(combined.analisis_inconsistencias_ia)
        self.assertEqual(len(combined.acciones_revision_humana), 1)

    def test_cli_con_ai_review_exporta_campos_multi_modelo(self) -> None:
        sample_meta = [self._sample_meta().model_dump(exclude_none=True)]
        fake_vlm = VLMInferenceResult(
            catalogo=CatalogCopy(
                nombre_comercial="Conjunto Negro Sin Mangas Niña",
                descripcion_corta="Conjunto de dos piezas en color negro.",
                atributos_destacados=["Dos piezas", "Sin mangas"],
                bullets=["Top sin mangas", "Pantalón largo"],
                palabras_clave_seo=["conjunto niña", "conjunto negro"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Conjunto top sin mangas y pantalón",
                linea="Sets y conjuntos",
                es_conjunto=True,
                piezas_detectadas=["Top sin mangas", "Pantalón largo"],
                genero_sugerido="Niña",
                rango_edad_sugerido="8-14 años",
                tipo_manga="sin mangas",
                estilo="Urbano",
                ocasion_de_uso="Casual",
                temporada="Todo el año",
                color_dominante="Negro",
                colores_secundarios=["Blanco"],
                sugerencia_combinacion="Tenis blancos",
            ),
            evaluacion_foto=PhotoAssessment(tipo_toma="con modelo", encuadre="completo"),
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=1.0,
        )
        fake_audit = VisualMetadataAudit(
            coincide_con_imagen=False,
            confianza=0.95,
            campos_verificados=[
                FieldAuditCheck(
                    campo="color_base",
                    valor_metadata="Rosado pastel",
                    observado_en_imagen="Negro",
                    estado="INCONSISTENTE",
                    explicacion="Color no coincide.",
                )
            ],
            resumen_visual="No coincide con la foto.",
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=0.8,
        )
        fake_judge = InconsistencyModelReport(
            requiere_revision_humana=True,
            prioridad_revision="URGENTE",
            inconsistencias_detectadas=[],
            contradicciones_sutiles=["Nombre dice básico pero tiene estampado tipográfico."],
            acciones_sugeridas=["Revisar SKU y foto en ERP."],
            dictamen="Error crítico de catálogo.",
            modelo_usado="qwen2.5:3b",
            tiempo_inferencia_seg=0.5,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            meta_file = out_dir / "meta.json"
            meta_file.write_text(json.dumps(sample_meta, ensure_ascii=False), encoding="utf-8")
            with (
                patch("run_pipeline.check_ollama_health", return_value=True),
                patch("run_pipeline.classify_garment_visual", return_value=None),
                patch("run_pipeline.run_vlm_inference", return_value=fake_vlm),
                patch("run_pipeline.run_visual_metadata_audit", return_value=fake_audit),
                patch("run_pipeline.run_inconsistency_detector", return_value=fake_judge),
            ):
                code = cli.main(
                    [
                        "--metadata",
                        str(meta_file),
                        "--output-dir",
                        str(out_dir),
                        "--ai-review",
                        "--auditor-model",
                        "qwen2.5vl:3b",
                        "--inconsistency-model",
                        "qwen2.5:3b",
                    ]
                )

            self.assertEqual(code, 0)
            data = json.loads((out_dir / "catalogo_output.json").read_text(encoding="utf-8"))
            self.assertEqual(data[0]["validacion"]["prioridad_revision"], "URGENTE")
            self.assertEqual(data[0]["validacion"]["auditoria_visual_ia"]["confianza"], 0.95)
            self.assertEqual(
                data[0]["validacion"]["analisis_inconsistencias_ia"]["modelo_usado"],
                "qwen2.5:3b",
            )

            with (out_dir / "catalogo_output.csv").open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["prioridad_revision"], "URGENTE")
            self.assertEqual(rows[0]["modelo_detector_inconsistencias"], "qwen2.5:3b")

            md = (out_dir / "revision_humana.md").read_text(encoding="utf-8")
            self.assertIn("Auditoría Visual IA", md)
            self.assertIn("URGENTE", md)
            self.assertIn("Revisar SKU y foto en ERP.", md)

    def test_auto_error_checker_revisa_toda_la_metadata_y_aplica_correcciones(self) -> None:
        catalogo = CatalogCopy(
            nombre_comercial="Camisa Polo Bebé",
            descripcion_corta="Camisa polo infantil básica.",
            atributos_destacados=["Polo", "Manga corta"],
            bullets=["Cuello polo con botones"],
            palabras_clave_seo=["polo bebe", "camisa niño"],
        )
        enriched = EnrichedMetadata(
            tipo_prenda="Camisa polo",
            linea="Ropa interior",
            es_conjunto=False,
            piezas_detectadas=["Camisa polo"],
            genero_sugerido="Bebé niño",
            rango_edad_sugerido="2-7 años",
            tipo_manga="manga larga",
            tipo_cuello="polo",
            silueta_fit="regular",
            estampado_patron="liso",
            detalles_visibles=["botones frontales"],
            estilo="Fondo plano",
            ocasion_de_uso="Casual",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=[],
            sugerencia_combinacion="Jean clásico",
        )
        mock_review = {
            "requiere_revision": True,
            "nivel_alerta": "CRITICO",
            "resumen_alerta": "He detectado inconsistencias en género, línea, manga y estilo; revisa los cambios sugeridos.",
            "errores_detectados": [
                {
                    "campo": "genero_sugerido",
                    "valor_actual": "Bebé niño",
                    "mejora_sugerida": "Niño",
                    "severidad": "ALTA",
                    "motivo": "La proporción y talla de la prenda corresponde a niño (2-7 años), no a bebé.",
                },
                {
                    "campo": "linea",
                    "valor_actual": "Ropa interior",
                    "mejora_sugerida": "Superiores",
                    "severidad": "ALTA",
                    "motivo": "Es una camisa polo exterior, pertenece a Superiores.",
                },
                {
                    "campo": "tipo_manga",
                    "valor_actual": "manga larga",
                    "mejora_sugerida": "manga corta",
                    "severidad": "MEDIA",
                    "motivo": "En la fotografía las mangas son cortas.",
                },
                {
                    "campo": "estilo",
                    "valor_actual": "Fondo plano",
                    "mejora_sugerida": "Clásico",
                    "severidad": "BAJA",
                    "motivo": "Fondo plano describe la fotografía, no el estilo de moda.",
                },
                {
                    "campo": "palabras_clave_seo",
                    "valor_actual": "polo bebe, camisa niño",
                    "mejora_sugerida": "polo niño, camisa polo negra, moda infantil",
                    "severidad": "BAJA",
                    "motivo": "Actualizar etiquetas SEO para que coincidan con segmento Niño.",
                },
            ],
        }
        with patch("src.review_models.requests.post", return_value=_mock_http_response(mock_review)) as mock_post:
            report = run_automatic_error_checker(
                image_base64="AAAA",
                color_cv=self._sample_color(),
                catalogo=catalogo,
                enriched=enriched,
                model="qwen2.5vl:3b",
            )

        # Verificar que el prompt incluye toda la metadata enriquecida y las señales deterministas
        sent_body = mock_post.call_args.kwargs["json"]
        sent_user_prompt = sent_body["messages"][1]["content"]
        self.assertIn("tipo_cuello", sent_user_prompt)
        self.assertIn("detalles_visibles", sent_user_prompt)
        self.assertIn("palabras_clave_seo", sent_user_prompt)
        self.assertIn("Contradicción entre `genero_sugerido='Bebé niño'`", sent_user_prompt)

        self.assertTrue(report.requiere_revision)
        self.assertEqual(report.nivel_alerta, "CRITICO")
        self.assertEqual(len(report.errores_detectados), 5)

        output = PipelineOutput(
            sku="OFF-AUTO-01",
            image_file="imagen-camisa-polo.webp",
            color_cv=self._sample_color(),
            catalogo=catalogo,
            metadata_enriquecida=enriched,
            validacion=ValidationResult(
                estado="SIN_METADATA",
                requiere_revision_humana=False,
                resumen="Solo foto.",
            ),
            revision_automatica=report,
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=1.0,
        )
        updated, applied = apply_suggested_corrections(output, report.errores_detectados)

        self.assertEqual(len(applied), 5)
        self.assertEqual(updated.metadata_enriquecida.genero_sugerido, "Niño")
        self.assertEqual(updated.metadata_enriquecida.linea, "Superiores")
        self.assertEqual(updated.metadata_enriquecida.tipo_manga, "manga corta")
        self.assertEqual(updated.metadata_enriquecida.estilo, "Clásico")
        self.assertEqual(
            updated.catalogo.palabras_clave_seo,
            ["polo niño", "camisa polo negra", "moda infantil"],
        )
        self.assertIsNotNone(updated.revision_automatica)
        self.assertFalse(updated.revision_automatica.requiere_revision)
        self.assertEqual(updated.revision_automatica.nivel_alerta, "OK")

    def test_auto_error_checker_ignora_valores_invalidos_al_aplicar(self) -> None:
        output = PipelineOutput(
            sku="OFF-AUTO-02",
            image_file="imagen-camisa-polo.webp",
            color_cv=self._sample_color(),
            catalogo=CatalogCopy(
                nombre_comercial="Camisa Polo Negra Niño",
                descripcion_corta="Polo infantil.",
                atributos_destacados=["Polo"],
                bullets=["Algodón"],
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
                sugerencia_combinacion="Jean",
            ),
            validacion=ValidationResult(
                estado="SIN_METADATA",
                requiere_revision_humana=False,
                resumen="Solo foto.",
            ),
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=1.0,
        )
        bad_corrections = [
            SuggestedCorrection(
                campo="genero_sugerido",
                valor_actual="Niño",
                mejora_sugerida="ValorNoPermitido",
                severidad="MEDIA",
                motivo="Prueba de validación de enum cerrado.",
            )
        ]
        updated, applied = apply_suggested_corrections(output, bad_corrections)
        self.assertEqual(len(applied), 0)
        self.assertEqual(updated.metadata_enriquecida.genero_sugerido, "Niño")


if __name__ == "__main__":
    unittest.main()
