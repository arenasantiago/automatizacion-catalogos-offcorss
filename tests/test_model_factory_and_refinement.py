"""Pruebas unitarias para model_factory.py y el bucle de refinamiento guiado por error."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingestion import ingest_image
from src.model_factory import (
    DerivedModelConfig,
    create_derived_model,
    delete_derived_model,
    list_detailed_ollama_models,
    list_saved_modelfiles,
    render_modelfile,
)
from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    ImageQualityCV,
    PhotoAssessment,
    VisualClassifierPrior,
)
from src.vision_cv import build_three_zone_subsample_collage
from src.vlm_inference import (
    VLMCombinedOutput,
    VLMRequestSchema,
    _detect_output_quality_issues,
    _sanitize_vlm_output,
    compute_extraction_confidence,
    normalize_spanish_fashion_text,
    prepare_vlm_image_bundle,
    refine_vlm_with_error_feedback,
    run_vlm_inference,
)


class TestModelFactoryAndRefinement(unittest.TestCase):
    def test_render_modelfile_conserva_base_y_parametros(self) -> None:
        cfg = DerivedModelConfig(
            name="offcorss-vision-test:latest",
            base_model="qwen2.5vl:3b",
            temperature=0.04,
            top_p=0.82,
            top_k=18,
            repeat_penalty=1.14,
            num_ctx=3072,
            num_predict=1200,
            system_prompt="Instrucción visual personalizada.",
        )
        text = render_modelfile(cfg)
        self.assertIn("FROM qwen2.5vl:3b", text)
        self.assertIn("PARAMETER temperature 0.04", text)
        self.assertIn("PARAMETER top_p 0.82", text)
        self.assertIn("PARAMETER repeat_penalty 1.14", text)
        self.assertIn("Instrucción visual personalizada.", text)

    def test_protege_modelo_original_contra_sobrescritura_o_borrado(self) -> None:
        same_name = DerivedModelConfig(name="qwen2.5vl:3b", base_model="qwen2.5vl:3b")
        with self.assertRaises(ValueError):
            create_derived_model(same_name, save_to_disk=False)

        with self.assertRaises(ValueError):
            delete_derived_model("qwen2.5vl:3b")

    def test_lista_modelos_detallados_y_modelfiles_guardados(self) -> None:
        mock_tags = MagicMock()
        mock_tags.raise_for_status.return_value = None
        mock_tags.json.return_value = {
            "models": [
                {
                    "name": "qwen2.5vl:3b",
                    "size": 3_400_000_000,
                    "digest": "fb90415cde1e9999",
                    "modified_at": "2026-12-28T15:11:26Z",
                    "details": {
                        "family": "qwen25vl",
                        "parameter_size": "3.8B",
                        "quantization_level": "Q4_K_M",
                    },
                },
                {
                    "name": "offcorss-vision:latest",
                    "size": 3_400_000_000,
                    "digest": "7fd410409a149999",
                    "modified_at": "2026-12-29T05:04:40Z",
                    "details": {
                        "family": "qwen25vl",
                        "parameter_size": "3.8B",
                        "quantization_level": "Q4_K_M",
                    },
                },
            ]
        }
        with patch("src.model_factory.requests.get", return_value=mock_tags):
            detailed = list_detailed_ollama_models()

        self.assertEqual(len(detailed), 2)
        # Derivados aparecen primero
        self.assertEqual(detailed[0]["name"], "offcorss-vision:latest")
        self.assertFalse(detailed[0]["is_base"])
        self.assertEqual(detailed[1]["name"], "qwen2.5vl:3b")
        self.assertTrue(detailed[1]["is_base"])

        saved = list_saved_modelfiles()
        filenames = {item["filename"] for item in saved}
        self.assertIn("Modelfile.offcorss-vision", filenames)
        self.assertIn("Modelfile.offcorss-auditor", filenames)

    def test_detecta_imprecisiones_semanticas_para_prompt_correctivo(self) -> None:
        color_cv = ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40])
        bad_output = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="OFFCORSS",
                descripcion_corta="Body para bebé niño.",
                atributos_destacados=["Body"],
                bullets=["Manga corta"],
                palabras_clave_seo=["body"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="body - one piece",
                linea="Ropa interior",
                es_conjunto=False,
                piezas_detectadas=["body"],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga corta",
                tipo_cuello="cuello polo",
                silueta_fit="fit",
                estampado_patron="rayas",
                detalles_visibles=["botones"],
                estilo="fondo plano",
                ocasion_de_uso="casual",
                temporada="verano",
                color_dominante="#0E1828",
                colores_secundarios=["rojo"],
                sugerencia_combinacion="short beige",
            ),
            evaluacion_foto=PhotoAssessment(),
        )
        issues = _detect_output_quality_issues(bad_output, color_cv=color_cv)
        joined = " ".join(issues)
        self.assertIn("nombre_comercial", joined)
        self.assertIn("Body - one piece", joined)
        self.assertIn("HEX", joined)
        self.assertIn("estilo", joined)
        self.assertIn("silueta_fit", joined)

    def test_refine_vlm_envia_turno_correctivo_con_error_explicito(self) -> None:
        color_cv = ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40])
        prev = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="Body Azul Marino",
                descripcion_corta="Body para bebé en azul marino.",
                atributos_destacados=["Body", "Cuello polo", "Manga corta"],
                bullets=["Cuello polo", "Rayas", "Manga corta"],
                palabras_clave_seo=["body", "bebe", "polo", "azul"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body tipo polo",
                linea="Ropa interior",
                es_conjunto=False,
                piezas_detectadas=["Body tipo polo"],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga corta",
                tipo_cuello="cuello polo",
                silueta_fit="regular",
                estampado_patron="rayas",
                detalles_visibles=["botones", "cuello polo"],
                estilo="fondo plano",
                ocasion_de_uso="casual",
                temporada="todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Rojo", "Blanco"],
                sugerencia_combinacion="Bermuda beige",
            ),
            evaluacion_foto=PhotoAssessment(
                tipo_toma="fondo plano / prenda sola",
                encuadre="prenda centrada",
                fondo_limpio=True,
                calidad_ecommerce="ALTA",
                observaciones=["Buena luz"],
            ),
        )

        corrected_dict = prev.model_dump()
        corrected_dict["metadata_enriquecida"]["linea"] = "Body - one piece"
        corrected_dict["metadata_enriquecida"]["estilo"] = "Casual clásico"

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "message": {"content": json.dumps(corrected_dict, ensure_ascii=False)}
        }

        captured_payloads = []

        def _capture_post(url, json=None, timeout=None):
            captured_payloads.append(json)
            return mock_resp

        with patch("src.vlm_inference.requests.post", side_effect=_capture_post):
            res = refine_vlm_with_error_feedback(
                image_base64="AAAA",
                color_cv=color_cv,
                previous_output=prev,
                error_feedback="La línea correcta es 'Body - one piece', no 'Ropa interior'; estilo debe ser 'Casual clásico'.",
                model="offcorss-vision:latest",
            )

        self.assertEqual(res.metadata_enriquecida.linea, "Body - one piece")
        self.assertEqual(res.metadata_enriquecida.estilo, "Casual clásico")
        self.assertEqual(len(captured_payloads), 1)
        sent_messages = captured_payloads[0]["messages"]
        self.assertEqual(len(sent_messages), 4)
        self.assertEqual(sent_messages[2]["role"], "assistant")
        self.assertIn("Body - one piece", sent_messages[3]["content"])

    def test_normaliza_anglicismos_y_limpia_alucinacion_botones_a_espanol(self) -> None:
        self.assertEqual(normalize_spanish_fashion_text("Jumpsuit"), "Enterizo")
        self.assertEqual(
            normalize_spanish_fashion_text("Two-piece tank top and wide-leg pants"),
            "Conjunto de dos piezas blusa sin mangas and pantalón pierna ancha",
        )

        color_cv = ColorInfo(hex="#141114", nombre_aproximado="Negro", rgb=[20, 17, 20], porcentaje_dominante=66.3)
        hallucinated = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="Vogue League",
                descripcion_corta="Jumpsuit con cuello redondo y botones en la parte superior.",
                atributos_destacados=[
                    "Jumpsuit con cuello redondo",
                    "Botones en la parte superior",
                    "Botones en la parte inferior",
                ],
                bullets=["Botones en la parte superior", "Botones en la parte inferior"],
                palabras_clave_seo=["jumpsuit", "botones", "botones superior", "botones inferior"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Jumpsuit",
                linea="Sets y conjuntos",
                es_conjunto=True,
                piezas_detectadas=["Jumpsuit", "Botones"],
                genero_sugerido="Niña",
                rango_edad_sugerido="8-14 años",
                tipo_manga="sin mangas",
                tipo_cuello="cuello redondo",
                silueta_fit="Regular",
                estampado_patron="Botones",
                detalles_visibles=["Botones en la parte superior", "Botones en la parte inferior"],
                estilo="Prenda sola",
                ocasion_de_uso="Casual",
                temporada="Verano",
                color_dominante="Negro",
                colores_secundarios=["Gris"],
                sugerencia_combinacion="Botones en la parte superior inferior",
                confianza_modelo=0.95,
            ),
            evaluacion_foto=PhotoAssessment(
                tipo_toma="fondo plano / prenda sola",
                encuadre="Prenda sola",
                fondo_limpio=True,
                calidad_ecommerce="BAJA",
                observaciones=["Caliidad baja"],
            ),
        )
        calidad_cv = ImageQualityCV(
            resolucion="800x1200",
            relacion_aspecto="2:3",
            nitidez_score=264.5,
            brillo_promedio=61.9,
            fondo_uniforme=True,
            color_fondo_hex="#C0BCB9",
            ocupacion_prenda_pct=47.9,
            nivel_calidad="ALTA",
            observaciones=[],
        )

        # Aunque el 3B reporte 0.95 de autoconfianza, el índice híbrido debe bajar del umbral 0.75
        conf = compute_extraction_confidence(
            raw_parsed=hallucinated,
            color_cv=color_cv,
            calidad_cv=calidad_cv,
            threshold=0.75,
            modelo_inicial="qwen2.5vl:3b",
        )
        self.assertLess(conf.indice_confianza, 0.75)
        self.assertEqual(conf.nivel_confianza, "BAJA")
        self.assertTrue(any("anglicismo" in f.lower() for f in conf.factores_penalizacion))
        self.assertTrue(any("piezas_detectadas" in f.lower() for f in conf.factores_penalizacion))

        sanitized = _sanitize_vlm_output(hallucinated, color_cv=color_cv)
        self.assertEqual(sanitized.metadata_enriquecida.tipo_prenda, "Enterizo")
        self.assertNotIn("Botones", sanitized.metadata_enriquecida.piezas_detectadas)
        self.assertEqual(sanitized.metadata_enriquecida.estilo, "Casual")
        self.assertEqual(sanitized.metadata_enriquecida.estampado_patron, "Liso")
        self.assertNotIn("jumpsuit", sanitized.catalogo.descripcion_corta.lower())

    def test_tres_submuestreos_y_bundle_vlm_sobre_imagen_real(self) -> None:
        img_path = Path("data/input/conjunto-niñas.webp")
        ing = ingest_image(img_path)
        collage, zones = build_three_zone_subsample_collage(ing.image)
        self.assertEqual(len(zones), 3)
        self.assertEqual([z.zona for z in zones], ["superior", "media", "inferior"])
        self.assertEqual(collage.size, (420, 140))

        # En modo rápido por defecto: 1 sola imagen nítida (672px tras recorte de fondo; mismos 1.066 tokens mínimos de Qwen2.5-VL) + 3 zonas CV
        fast_bundle = prepare_vlm_image_bundle(ing.image, include_three_zone_subsamples=False)
        self.assertLessEqual(max(fast_bundle.primary_size), 672)
        self.assertGreater(max(fast_bundle.primary_size), 400)
        self.assertIsNone(fast_bundle.subsample_collage_base64)
        self.assertEqual(len(fast_bundle.zones_info), 3)

        # Con collage explícito (respaldo/refinamiento): incluye también la tira compacta de 3 zonas
        full_bundle = prepare_vlm_image_bundle(ing.image, include_three_zone_subsamples=True)
        self.assertIsNotNone(full_bundle.subsample_collage_base64)
        self.assertEqual(len(full_bundle.zones_info), 3)

    def test_sanitizer_corrige_body_como_conjunto_y_limpia_seo_largo(self) -> None:
        color_cv = ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40], porcentaje_dominante=43.3)
        buggy_body = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="Body azul marino con cuello polo",
                descripcion_corta="Body para bebé niño.",
                atributos_destacados=["Cuello polo", "Botones"],
                bullets=["Diseño tricolor", "Cuello polo"],
                palabras_clave_seo=[
                    "body azul marino bebé niño, polo neck baby boy body, cute baby clothes",
                    "frase exageradamente larga de muchas palabras que no deberia quedarse como etiqueta seo valida",
                ],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body - one piece",
                linea="Sets y conjuntos",
                es_conjunto=True,
                piezas_detectadas=["Blusa sin mangas", "Pantalón pierna ancha"],
                genero_sugerido="Niño",
                rango_edad_sugerido="2-7 años",
                tipo_manga="manga corta",
                tipo_cuello="cuello polo",
                silueta_fit="regular",
                estampado_patron="bloques de color",
                detalles_visibles=["botones en cuello"],
                estilo="Casual",
                ocasion_de_uso="playtime",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Rojo", "Blanco"],
                sugerencia_combinacion="Bermuda beige",
            ),
            evaluacion_foto=PhotoAssessment(),
        )
        sanitized = _sanitize_vlm_output(buggy_body, color_cv=color_cv)
        self.assertEqual(sanitized.metadata_enriquecida.linea, "Body - one piece")
        self.assertFalse(sanitized.metadata_enriquecida.es_conjunto)
        self.assertEqual(len(sanitized.metadata_enriquecida.piezas_detectadas), 1)
        self.assertEqual(sanitized.metadata_enriquecida.ocasion_de_uso, "juego diario")
        self.assertTrue(all("," not in tag for tag in sanitized.catalogo.palabras_clave_seo))
        self.assertTrue(all("polo neck" not in tag for tag in sanitized.catalogo.palabras_clave_seo))

    def test_routing_por_confianza_escala_a_modelo_de_respaldo(self) -> None:
        color_cv = ColorInfo(hex="#141114", nombre_aproximado="Negro", rgb=[20, 17, 20], porcentaje_dominante=66.3)
        weak_output = {
            "catalogo": {
                "nombre_comercial": "Vogue League",
                "descripcion_corta": "Jumpsuit negro con botones en la parte superior.",
                "atributos_destacados": ["Jumpsuit", "Botones en la parte superior", "Botones en la parte inferior"],
                "bullets": ["Botones en la parte superior", "Botones en la parte inferior", "Cuello redondo"],
                "palabras_clave_seo": ["jumpsuit", "botones", "botones superior", "botones inferior"],
            },
            "metadata_enriquecida": {
                "tipo_prenda": "Jumpsuit",
                "linea": "Sets y conjuntos",
                "es_conjunto": True,
                "piezas_detectadas": ["Jumpsuit", "Botones"],
                "genero_sugerido": "Niña",
                "rango_edad_sugerido": "8-14 años",
                "tipo_manga": "sin mangas",
                "tipo_cuello": "cuello redondo",
                "silueta_fit": "Regular",
                "estampado_patron": "Botones",
                "detalles_visibles": ["Botones en la parte superior", "Botones en la parte inferior"],
                "estilo": "Prenda sola",
                "ocasion_de_uso": "Casual",
                "temporada": "Todo el año",
                "color_dominante": "Negro",
                "colores_secundarios": ["Blanco"],
                "sugerencia_combinacion": "Botones en la parte superior inferior",
                "confianza_modelo": 0.90,
            },
            "evaluacion_foto": {
                "tipo_toma": "fondo plano / prenda sola",
                "encuadre": "Prenda sola",
                "fondo_limpio": True,
                "calidad_ecommerce": "BAJA",
                "observaciones": ["Fondo limpio"],
            },
        }
        strong_output = {
            "catalogo": {
                "nombre_comercial": "Conjunto Negro Winter League de Blusa sin Mangas y Pantalón Niña",
                "descripcion_corta": "Conjunto juvenil negro de blusa sin mangas con bolero en cintura y pantalón de pierna ancha.",
                "atributos_destacados": ["Conjunto dos piezas", "Blusa con bolero", "Pantalón pierna ancha"],
                "bullets": [
                    "Blusa sin mangas con estampado frontal Winter League",
                    "Detalle de bolero en la cintura",
                    "Pantalón negro de bota ancha con franja lateral",
                ],
                "palabras_clave_seo": ["conjunto niña", "conjunto negro", "blusa sin mangas", "pantalón pierna ancha"],
            },
            "metadata_enriquecida": {
                "tipo_prenda": "Conjunto de blusa sin mangas y pantalón",
                "linea": "Sets y conjuntos",
                "es_conjunto": True,
                "piezas_detectadas": ["Blusa sin mangas", "Pantalón pierna ancha"],
                "genero_sugerido": "Niña",
                "rango_edad_sugerido": "8-14 años",
                "tipo_manga": "sin mangas",
                "tipo_cuello": "cuello redondo",
                "silueta_fit": "pierna ancha",
                "estampado_patron": "estampado tipográfico",
                "detalles_visibles": ["bolero en cintura", "estampado frontal", "franja lateral blanca"],
                "estilo": "Urbano",
                "ocasion_de_uso": "Casual",
                "temporada": "Todo el año",
                "color_dominante": "Negro",
                "colores_secundarios": ["Blanco"],
                "sugerencia_combinacion": "Tenis blancos casuales",
                "confianza_modelo": 0.92,
            },
            "evaluacion_foto": {
                "tipo_toma": "con modelo",
                "encuadre": "cuerpo completo",
                "fondo_limpio": True,
                "calidad_ecommerce": "ALTA",
                "observaciones": ["Excelente nitidez y encuadre completo."],
            },
        }

        resp1 = MagicMock(ok=True, status_code=200)
        resp1.json.return_value = {"message": {"content": json.dumps(weak_output, ensure_ascii=False)}}
        resp2 = MagicMock(ok=True, status_code=200)
        resp2.json.return_value = {"message": {"content": json.dumps(strong_output, ensure_ascii=False)}}

        called_models = []

        def _fake_post(url, json=None, timeout=None):
            called_models.append(json["model"])
            return resp1 if len(called_models) == 1 else resp2

        with (
            patch("src.vlm_inference.requests.post", side_effect=_fake_post),
            patch("src.vlm_inference.check_ollama_health", return_value=True),
        ):
            res = run_vlm_inference(
                image_base64="IMG_FULL",
                subsample_collage_base64="IMG_3ZONES",
                color_cv=color_cv,
                model="qwen2.5vl:3b",
                fallback_model="qwen2.5vl:7b",
                confidence_threshold=0.75,
            )

        self.assertEqual(called_models, ["qwen2.5vl:3b", "qwen2.5vl:7b"])
        self.assertEqual(res.modelo_usado, "qwen2.5vl:7b")
        self.assertEqual(res.metadata_enriquecida.tipo_prenda, "Conjunto de blusa sin mangas y pantalón")
        self.assertIsNotNone(res.confianza_extraccion)
        assert res.confianza_extraccion is not None
        self.assertTrue(res.confianza_extraccion.fallback_activado)
        self.assertEqual(res.confianza_extraccion.estrategia_usada, "fallback_modelo_respaldo")
        self.assertGreaterEqual(res.confianza_extraccion.indice_confianza, 0.90)

    def test_auto_ajusta_num_ctx_si_ollama_reporta_contexto_insuficiente(self) -> None:
        from src.vlm_inference import _compute_needed_num_ctx

        needed = _compute_needed_num_ctx(
            '{"error":"request (3875 tokens) exceeds the available context size (2048 tokens), try increasing it"}',
            current_ctx=2048,
            num_predict=850,
        )
        self.assertIsNotNone(needed)
        assert needed is not None
        self.assertGreaterEqual(needed, 3875 + 850)

    def test_esquema_vlm_ordena_observacion_y_metadata_antes_de_catalogo(self) -> None:
        fields = list(VLMRequestSchema.model_fields.keys())
        self.assertEqual(
            fields,
            ["observacion_visual", "metadata_enriquecida", "evaluacion_foto", "catalogo"],
        )

    def test_fashionclip_ancla_body_manga_y_tipo_toma_contra_alucinacion_vlm(self) -> None:
        color_cv = ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40], porcentaje_dominante=43.3)
        clip_prior = VisualClassifierPrior(
            tipo_prenda_top="Body tipo polo",
            linea_sugerida="Body - one piece",
            confianza_prenda=0.88,
            es_conjunto=False,
            confianza_conjunto=0.93,
            tipo_manga="manga corta",
            confianza_manga=0.85,
            tipo_toma="fondo plano / prenda sola",
            confianza_toma=0.96,
            rango_edad_sugerido="0-24 meses",
            confianza_edad=0.88,
            confianza_global=0.90,
        )
        hallucinated = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="Conjunto azul marino polo",
                descripcion_corta="Prenda infantil azul marino.",
                atributos_destacados=["Cuello polo", "Tricolor", "Cómodo"],
                bullets=["Diseño tricolor", "Cuello polo", "Botones"],
                palabras_clave_seo=["polo", "azul marino", "bebe", "infantil"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Enterizo",
                linea="Sets y conjuntos",
                es_conjunto=True,
                piezas_detectadas=["Blusa sin mangas", "Pantalón"],
                genero_sugerido="Niño",
                rango_edad_sugerido="2-7 años",
                tipo_manga="sin mangas",
                tipo_cuello="cuello polo",
                silueta_fit="regular",
                estampado_patron="bloques de color",
                detalles_visibles=["cuello polo", "botones"],
                estilo="Casual",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Rojo", "Blanco"],
                sugerencia_combinacion="Short beige",
                confianza_modelo=0.90,
            ),
            evaluacion_foto=PhotoAssessment(
                tipo_toma="con modelo",
                encuadre="centrado",
                fondo_limpio=True,
                calidad_ecommerce="ALTA",
                observaciones=["Buena luz"],
            ),
        )
        conf = compute_extraction_confidence(
            raw_parsed=hallucinated,
            color_cv=color_cv,
            visual_prior=clip_prior,
            modelo_inicial="qwen2.5vl:3b",
        )
        self.assertEqual(conf.confianza_visual_clip, 0.90)
        self.assertTrue(any("fashionclip" in f.lower() for f in conf.factores_penalizacion))

        anchored = _sanitize_vlm_output(hallucinated, color_cv=color_cv, visual_prior=clip_prior)
        self.assertEqual(anchored.metadata_enriquecida.linea, "Body - one piece")
        self.assertFalse(anchored.metadata_enriquecida.es_conjunto)
        self.assertEqual(anchored.metadata_enriquecida.tipo_manga, "manga corta")
        self.assertEqual(anchored.metadata_enriquecida.rango_edad_sugerido, "0-24 meses")
        self.assertEqual(anchored.metadata_enriquecida.genero_sugerido, "Bebé niño")
        self.assertEqual(anchored.evaluacion_foto.tipo_toma, "fondo plano / prenda sola")


if __name__ == "__main__":
    unittest.main()
