"""Pruebas unitarias de resiliencia para `ollama_client.py` y exportación CSV en memoria."""

from __future__ import annotations

import csv
import io
import json
import unittest
from unittest.mock import MagicMock

from pydantic import BaseModel

from src.exporter import export_csv_to_bytes
from src.ollama_client import call_ollama_structured_chat, extract_json_text
from src.schemas import CatalogCopy, ColorInfo, EnrichedMetadata, PipelineOutput, ValidationResult


class _MiniSchema(BaseModel):
    prenda: str
    color: str


class TestOllamaClientAndMemoryExport(unittest.TestCase):
    def test_extract_json_text_maneja_fences_y_texto_previo(self) -> None:
        raw_prose = 'Claro, aquí tienes la respuesta solicitada:\n{"prenda": "Body", "color": "Azul"}\nEspero que sirva.'
        self.assertEqual(extract_json_text(raw_prose), '{"prenda": "Body", "color": "Azul"}')

        raw_fence = '```json\n{"prenda": "Conjunto", "color": "Negro"}\n```'
        self.assertEqual(extract_json_text(raw_fence), '{"prenda": "Conjunto", "color": "Negro"}')

    def test_call_ollama_structured_chat_fallback_http_400_y_recuperacion_length(self) -> None:
        resp_400 = MagicMock(status_code=400, ok=False, text='{"error":"unsupported format schema"}')
        resp_eof = MagicMock(
            status_code=200,
            ok=True,
            json=lambda: {
                "done_reason": "length",
                "message": {"content": '{"prenda": "Conjunto", "col'},
            },
        )
        resp_ok = MagicMock(
            status_code=200,
            ok=True,
            json=lambda: {
                "done_reason": "stop",
                "message": {"content": json.dumps({"prenda": "Conjunto", "color": "Negro"})},
            },
        )
        calls: list[dict] = []

        def fake_post(url: str, json: dict, timeout: int):  # noqa: A002
            calls.append(json)
            if len(calls) == 1:
                return resp_400
            if len(calls) == 2:
                return resp_eof
            return resp_ok

        parsed, elapsed = call_ollama_structured_chat(
            messages=[{"role": "user", "content": "Analiza"}],
            schema_model=_MiniSchema,
            model="qwen2.5vl:3b",
            max_retries=1,
            num_predict=900,
            post_fn=fake_post,
        )

        self.assertEqual(parsed.prenda, "Conjunto")
        self.assertEqual(parsed.color, "Negro")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(len(calls), 3)
        # Llamada 2 cayó de schema a "json" y llamada 3 incrementó num_predict tras truncado
        self.assertEqual(calls[1]["format"], "json")
        self.assertGreater(calls[2]["options"]["num_predict"], 900)

    def test_export_csv_to_bytes_en_memoria_con_bom(self) -> None:
        item = PipelineOutput(
            sku="OFF-MEM-01",
            image_file="body.webp",
            modo_entrada="solo_foto",
            color_cv=ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40], porcentaje_dominante=75.0),
            catalogo=CatalogCopy(
                nombre_comercial="Body Polo Azul Marino Bebé",
                descripcion_corta="Body manga corta con cuello polo.",
                atributos_destacados=["Cuello polo", "Manga corta"],
                bullets=["Diseño cómodo", "Fácil de vestir"],
                palabras_clave_seo=["body bebe", "body polo"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body tipo polo",
                linea="Body - one piece",
                es_conjunto=False,
                piezas_detectadas=["Body tipo polo"],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga corta",
                tipo_cuello="cuello polo",
                silueta_fit="regular",
                estampado_patron="liso",
                detalles_visibles=["botones frontales"],
                estilo="Casual",
                ocasion_de_uso="Uso diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Rojo"],
                sugerencia_combinacion="Pantalón cómodo.",
            ),
            validacion=ValidationResult(
                estado="SIN_METADATA",
                requiere_revision_humana=False,
                prioridad_revision="NINGUNA",
                inconsistencias=[],
                resumen="Extracción directa.",
            ),
            modelo_usado="offcorss-vision:latest",
            tiempo_inferencia_seg=1.0,
        )

        raw = export_csv_to_bytes([item])
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sku"], "OFF-MEM-01")
        self.assertEqual(rows[0]["linea"], "Body - one piece")


if __name__ == "__main__":
    unittest.main()
