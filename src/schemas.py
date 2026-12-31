"""Contratos de datos Pydantic v2 para el pipeline multimodal local OFFCORSS.

Soporta dos modos de entrada:
- `solo_foto`: extracción enriquecida directamente desde una o varias imágenes (sin ERP).
- `foto_con_erp`: extracción enriquecida + auditoría de inconsistencias contra metadata ERP.
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

GeneroCatalogo = Literal["Bebé niño", "Bebé niña", "Niño", "Niña", "Unisex"]

RangoEdadCatalogo = Literal[
    "0-24 meses",
    "2-7 años",
    "8-14 años",
    "No determinable",
]

TipoManga = Literal[
    "sin mangas",
    "manga corta",
    "manga larga",
    "manga tres cuartos",
    "no aplica",
]

TipoTomaFoto = Literal[
    "con modelo",
    "fondo plano / prenda sola",
    "maniquí / invisible",
    "estilo de vida / exterior",
    "otro",
]

CalidadFotoNivel = Literal["ALTA", "MEDIA", "BAJA"]

FieldAuditStatus = Literal["CORRECTO", "INCONSISTENTE", "NO_VERIFICABLE"]

ReviewPriority = Literal["NINGUNA", "NORMAL", "URGENTE"]

ProposalStatus = Literal["PROPUESTO", "APROBADO", "REQUIERE_AJUSTES"]

AlertLevel = Literal["OK", "VERIFICAR", "CRITICO"]

CreativePolicyLevel = Literal[
    "VARIACION_FONDO_CONTROLADA",
    "SOLO_EDICION_DETERMINISTA",
    "BLOQUEADO_IA_GENERATIVA",
]

LineaCatalogo = Literal[
    "Accesorios",
    "Bermudas y pantalonetas",
    "Body - one piece",
    "Buzos y chaquetas",
    "Camisas",
    "Camisetas",
    "Faldas y shorts",
    "Inferiores",
    "Jeans y pantalones",
    "Leggins y pantalón de sudadera",
    "Overalls",
    "Pantalón de sudadera",
    "Pijamas",
    "Ropa interior",
    "Sets y conjuntos",
    "Superiores",
    "Trajes de baño",
    "Vestidos",
    "Vestidos de baño",
    "Zapatos",
    "Denim",
    "Escolar",
    "Licencias",
    "Línea Deportiva",
    "Uniformes",
    "Cuidado personal",
    "Mascotas",
]


class ProductInputMetadata(BaseModel):
    """Metadata base opcional que puede llegar desde el equipo de catálogo o ERP."""

    sku: str = Field(..., description="Identificador único del producto o foto")
    referencia: Optional[str] = Field(
        None, description="Referencia numérica interna de Offcorss (ej. 3111856)"
    )
    image_file: str = Field(..., description="Nombre del archivo de imagen")
    nombre_base: Optional[str] = Field(None, description="Nombre registrado actualmente en sistema")
    tipo_prenda_base: Optional[str] = Field(
        None, description="Tipo de prenda registrado (ej. Body tipo polo, Conjunto)"
    )
    es_conjunto: Optional[bool] = Field(
        None, description="Indica si corresponde a un set/conjunto de 2 o más piezas"
    )
    tipo_manga_base: Optional[str] = Field(
        None, description="Tipo de manga registrado (sin mangas, manga corta, manga larga)"
    )
    color_base: Optional[str] = Field(
        None, description="Color principal o combinación registrada en metadata"
    )
    genero_base: Optional[GeneroCatalogo] = Field(
        None, description="Segmento de género estandarizado según catálogo Offcorss"
    )
    rango_edad_base: Optional[str] = Field(
        None, description="Etapa o rango de edad (ej. 0-24 meses, 2-7 años, 8-14 años)"
    )
    linea_base: Optional[LineaCatalogo] = Field(
        None, description="Línea o categoría navegable del catálogo Offcorss para ubicar el producto"
    )
    composicion_base: Optional[str] = Field(
        None, description="Composición de materiales desde ERP (ej. 100% Algodón)"
    )
    temporada_base: Optional[str] = Field(None, description="Temporada o clima esperado")

    def has_erp_metadata(self) -> bool:
        """Indica si existe al menos un campo de metadata ERP para contrastar."""
        erp_fields = (
            self.nombre_base,
            self.tipo_prenda_base,
            self.es_conjunto,
            self.tipo_manga_base,
            self.color_base,
            self.genero_base,
            self.rango_edad_base,
            self.linea_base,
            self.composicion_base,
            self.temporada_base,
        )
        for value in erp_fields:
            if isinstance(value, str):
                if value.strip():
                    return True
            elif value is not None:
                return True
        return False


class ColorSwatch(BaseModel):
    """Muestra individual dentro de la paleta cromática extraída por K-Means."""

    hex: str
    nombre_aproximado: str
    rgb: List[int]
    porcentaje: float = Field(
        ..., ge=0.0, le=100.0, description="Porcentaje de píxeles de la prenda en este clúster"
    )


class ColorInfo(BaseModel):
    """Color dominante y paleta cromática completa extraída por visión por computador."""

    hex: str
    nombre_aproximado: str
    rgb: List[int]
    porcentaje_dominante: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Porcentaje de cobertura del color dominante sobre la prenda",
    )
    paleta: List[ColorSwatch] = Field(
        default_factory=list,
        description="Paleta completa ordenada de mayor a menor cobertura (K-Means + HSV)",
    )


class ZoneSubsampleInfo(BaseModel):
    """Submuestreo determinista de una de las 3 zonas verticales de la prenda (superior/media/inferior)."""

    zona: Literal["superior", "media", "inferior"]
    etiqueta: str
    bbox_rel: List[float] = Field(
        default_factory=list,
        description="Recuadro relativo [x1, y1, x2, y2] normalizado entre 0 y 1",
    )
    color_dominante: str
    color_hex: str
    porcentaje_dominante: float = Field(default=0.0, ge=0.0, le=100.0)
    ocupacion_pct: float = Field(default=0.0, ge=0.0, le=100.0)


class ExtractionConfidenceReport(BaseModel):
    """Índice híbrido de confianza (VLM + FashionCLIP + reglas deterministas) y trazabilidad de enrutamiento."""

    indice_confianza: float = Field(
        ..., ge=0.0, le=1.0, description="Índice combinado final de confianza de la metadata (0.0 a 1.0)"
    )
    confianza_vlm: float = Field(default=0.8, ge=0.0, le=1.0)
    confianza_visual_clip: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confianza_reglas: float = Field(default=1.0, ge=0.0, le=1.0)
    umbral_fallback: float = Field(default=0.75, ge=0.0, le=1.0)
    nivel_confianza: CalidadFotoNivel = "MEDIA"
    fallback_activado: bool = False
    modelo_inicial: str = ""
    modelo_final: str = ""
    estrategia_usada: str = "estandar_3_submuestreos"
    submuestreos_usados: int = 3
    factores_penalizacion: List[str] = Field(default_factory=list)


class VisualClassifierPrior(BaseModel):
    """Señales visuales zero-shot (FashionCLIP local en CPU) con probabilidades reales."""

    modelo_clasificador: str = "patrickjohncyh/fashion-clip"
    tipo_prenda_top: str
    linea_sugerida: LineaCatalogo
    confianza_prenda: float = Field(..., ge=0.0, le=1.0)
    es_conjunto: bool
    confianza_conjunto: float = Field(..., ge=0.0, le=1.0)
    tipo_manga: TipoManga
    confianza_manga: float = Field(..., ge=0.0, le=1.0)
    tipo_toma: TipoTomaFoto
    confianza_toma: float = Field(..., ge=0.0, le=1.0)
    rango_edad_sugerido: RangoEdadCatalogo = "No determinable"
    confianza_edad: float = Field(default=0.5, ge=0.0, le=1.0)
    confianza_global: float = Field(..., ge=0.0, le=1.0)
    top_candidatos: List[dict] = Field(default_factory=list)
    tiempo_clasificacion_seg: float = 0.0


class ImageQualityCV(BaseModel):
    """Métricas deterministas de calidad técnica de la foto para e-commerce."""

    resolucion: str = Field(..., description="Resolución original en píxeles (ej. 1000x1250)")
    relacion_aspecto: str = Field(..., description="Relación de aspecto aproximada (ej. 4:5)")
    nitidez_score: float = Field(..., ge=0.0, description="Índice de nitidez por varianza Laplaciana")
    brillo_promedio: float = Field(
        ..., ge=0.0, le=100.0, description="Brillo promedio de la imagen en porcentaje (0-100%)"
    )
    fondo_uniforme: bool = Field(
        ..., description="True si los bordes indican un fondo limpio y uniforme de estudio"
    )
    color_fondo_hex: str = Field(..., description="Color HEX estimado del fondo de la imagen")
    ocupacion_prenda_pct: float = Field(
        ..., ge=0.0, le=100.0, description="Porcentaje de píxeles de primer plano dentro del ROI"
    )
    nivel_calidad: CalidadFotoNivel
    observaciones: List[str] = Field(default_factory=list)


class PhotoAssessment(BaseModel):
    """Evaluación visual de la foto inferida por el VLM para catálogo digital."""

    tipo_toma: TipoTomaFoto = Field(
        default="otro", description="Modalidad fotográfica observada"
    )
    encuadre: str = Field(
        default="No especificado",
        description="Descripción breve del encuadre (ej. cuerpo completo, prenda centrada, plano medio)",
    )
    fondo_limpio: bool = Field(
        default=True, description="Indica si el fondo es limpio y apto para e-commerce"
    )
    calidad_ecommerce: CalidadFotoNivel = Field(
        default="MEDIA", description="Valoración general de aptitud visual para publicación"
    )
    observaciones: List[str] = Field(
        default_factory=list,
        description="Recomendaciones visuales concretas (ej. agregar foto trasera o de detalle)",
    )


class CatalogCopy(BaseModel):
    """Función 1: Texto comercial y SEO listo para catálogo digital."""

    nombre_comercial: str = Field(
        ..., description="Título comercial descriptivo y atractivo para e-commerce (nunca solo la marca)"
    )
    descripcion_corta: str = Field(..., description="Descripción concisa de 1 a 2 frases")
    atributos_destacados: List[str] = Field(
        default_factory=list, description="3 a 6 chips o atributos filtrables destacados"
    )
    bullets: List[str] = Field(default_factory=list, description="3 a 5 bullets clave del producto")
    palabras_clave_seo: List[str] = Field(
        default_factory=list,
        description="5 a 8 palabras clave / etiquetas de búsqueda para e-commerce en español",
    )


class EnrichedMetadata(BaseModel):
    """Función 2: Atributos detallados y metadata enriquecida inferida desde la foto."""

    tipo_prenda: str = Field(..., description="Tipo específico de prenda detectada en la imagen")
    linea: LineaCatalogo = Field(
        ..., description="Línea o categoría navegable del catálogo sugerida para ubicar la prenda"
    )
    es_conjunto: bool = Field(
        default=False, description="True si la foto muestra un conjunto o set de 2 o más piezas"
    )
    piezas_detectadas: List[str] = Field(
        default_factory=list,
        description="Lista de prendas/piezas visibles en la foto (ej. ['Camiseta manga larga', 'Jogger'])",
    )
    genero_sugerido: GeneroCatalogo = Field(
        default="Unisex", description="Segmento de género sugerido visualmente"
    )
    rango_edad_sugerido: RangoEdadCatalogo = Field(
        default="No determinable", description="Etapa o rango de edad estimado visualmente"
    )
    tipo_manga: TipoManga = Field(
        default="no aplica", description="Tipo de manga visible en la prenda superior o principal"
    )
    tipo_cuello: str = Field(
        default="no aplica",
        description="Tipo de cuello o escote visible (ej. cuello polo, cuello redondo, tiras, capota)",
    )
    silueta_fit: str = Field(
        default="regular",
        description="Silueta o calce visible (ej. regular, holgado, ajustado, pierna ancha)",
    )
    estampado_patron: str = Field(
        default="liso",
        description="Estampado o patrón predominante (ej. liso, rayas, estampado gráfico, tipográfico)",
    )
    detalles_visibles: List[str] = Field(
        default_factory=list,
        description="Detalles constructivos visibles (ej. broches inferiores, bolsillos, cintura elástica, boleros)",
    )
    estilo: str
    ocasion_de_uso: str
    temporada: str
    color_dominante: str = Field(
        ..., description="Nombre comercial en español del color dominante (nunca código HEX)"
    )
    colores_secundarios: List[str] = Field(default_factory=list)
    sugerencia_combinacion: str
    confianza_modelo: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Autoevaluación de confianza del modelo sobre los atributos extraídos (0.0 a 1.0)",
    )


class InconsistencyItem(BaseModel):
    """Detalle de una discrepancia detectada entre imagen y metadata base."""

    campo: str
    valor_metadata: str
    valor_detectado: str
    severidad: Literal["BAJA", "MEDIA", "ALTA"]
    motivo: str


class FieldAuditCheck(BaseModel):
    """Verificación campo por campo del Modelo Auditor Visual (Imagen vs. Metadata dada)."""

    campo: str
    valor_metadata: str
    observado_en_imagen: str
    estado: FieldAuditStatus
    explicacion: str


class VisualMetadataAudit(BaseModel):
    """Salida del Modelo 2: analiza la metadata entregada frente a la imagen real."""

    coincide_con_imagen: bool
    confianza: float = Field(default=0.0, ge=0.0, le=1.0)
    campos_verificados: List[FieldAuditCheck] = Field(default_factory=list)
    resumen_visual: str
    modelo_usado: str = ""
    tiempo_inferencia_seg: float = 0.0


class InconsistencyModelReport(BaseModel):
    """Salida del Modelo 3: juez detector de inconsistencias para triaje de revisión humana."""

    requiere_revision_humana: bool
    prioridad_revision: ReviewPriority = "NINGUNA"
    inconsistencias_detectadas: List[InconsistencyItem] = Field(default_factory=list)
    contradicciones_sutiles: List[str] = Field(default_factory=list)
    acciones_sugeridas: List[str] = Field(default_factory=list)
    dictamen: str
    modelo_usado: str = ""
    tiempo_inferencia_seg: float = 0.0


class ValidationResult(BaseModel):
    """Función 3: Resultado consolidado de validación (reglas + modelos IA) para revisión humana."""

    estado: Literal["OK", "REVISAR", "SIN_METADATA"]
    requiere_revision_humana: bool
    prioridad_revision: ReviewPriority = "NINGUNA"
    inconsistencias: List[InconsistencyItem] = Field(default_factory=list)
    resumen: str
    auditoria_visual_ia: Optional[VisualMetadataAudit] = None
    analisis_inconsistencias_ia: Optional[InconsistencyModelReport] = None
    acciones_revision_humana: List[str] = Field(default_factory=list)


class CatalogProposal(BaseModel):
    """Propuesta de alta al catálogo e-commerce OFFCORSS generada desde la Vista E-Commerce."""

    sku: str
    nombre_comercial: str
    eyebrow_coleccion: str = "MODA"
    linea: str = "Superiores"
    genero_sugerido: str = "Unisex"
    rango_edad_sugerido: str = "No determinable"
    precio_regular_cop: int = Field(default=79990, ge=0)
    descuento_pct: int = Field(default=0, ge=0, le=90)
    precio_final_cop: int = Field(default=79990, ge=0)
    tallas_sugeridas: List[str] = Field(default_factory=list)
    color_dominante: str = ""
    color_cv_hex: str = "#F1F1F3"
    descripcion_corta: str = ""
    bullets: List[str] = Field(default_factory=list)
    palabras_clave_seo: List[str] = Field(default_factory=list)
    card_image_file: str = ""
    card_dimensions: str = "800x1200"
    card_size_kb: float = 0.0
    estado_validacion_erp: str = "SIN_METADATA"
    estado_propuesta: ProposalStatus = "PROPUESTO"
    nota_revisor: str = ""
    creado_en: str = ""
    actualizado_en: str = ""


class SuggestedCorrection(BaseModel):
    """Posible error detectado automáticamente sobre la metadata generada + mejora sugerida."""

    campo: str
    valor_actual: str
    mejora_sugerida: str
    severidad: Literal["BAJA", "MEDIA", "ALTA"]
    motivo: str


class VisualRiskItem(BaseModel):
    """Riesgo o límite concreto de usar modelos de imagen (visión o generación) sobre esta prenda."""

    categoria: str
    nivel: Literal["ALTO", "MEDIO", "BAJO"]
    riesgo: str
    limite_modelo: str
    mitigacion: str


class VisualModelRiskReport(BaseModel):
    """Evaluación controlada de riesgos y límites del modelo de imagen para e-commerce OFFCORSS."""

    politica_creativa: CreativePolicyLevel
    resumen_politica: str
    permitido: List[str] = Field(default_factory=list)
    bloqueado: List[str] = Field(default_factory=list)
    limites_modelo_vision: List[str] = Field(default_factory=list)
    riesgos_detectados: List[VisualRiskItem] = Field(default_factory=list)


class AutoReviewReport(BaseModel):
    """Dictamen automático del 2.º prompt verificador (Imagen vs. Metadata generada) para alerta humana."""

    requiere_revision: bool = False
    nivel_alerta: AlertLevel = "OK"
    resumen_alerta: str = "Sin errores detectados. Lista para catálogo."
    errores_detectados: List[SuggestedCorrection] = Field(default_factory=list)
    modelo_usado: str = ""
    tiempo_verificacion_seg: float = 0.0


class PipelineOutput(BaseModel):
    """Salida completa del pipeline por cada producto o foto procesada."""

    sku: str
    image_file: str
    modo_entrada: Literal["solo_foto", "foto_con_erp"] = "solo_foto"
    color_cv: ColorInfo
    calidad_cv: Optional[ImageQualityCV] = None
    evaluacion_foto: Optional[PhotoAssessment] = None
    catalogo: CatalogCopy
    metadata_enriquecida: EnrichedMetadata
    validacion: ValidationResult
    revision_automatica: Optional[AutoReviewReport] = None
    submuestreos_zonas: List[ZoneSubsampleInfo] = Field(default_factory=list)
    clasificacion_visual: Optional[VisualClassifierPrior] = None
    confianza_extraccion: Optional[ExtractionConfidenceReport] = None
    modelo_usado: str
    tiempo_inferencia_seg: float
