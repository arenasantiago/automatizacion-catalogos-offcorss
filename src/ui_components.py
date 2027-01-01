"""Componentes visuales HTML/CSS reutilizables para la interfaz Streamlit OFFCORSS.

Separados de `app.py` para reducir acoplamiento (Clean Code) y centralizar el escape
seguro de contenido HTML sin llamadas a recursos externos (100% local).
"""

from __future__ import annotations

import html
from typing import List, Optional

import streamlit as st

from src.ecommerce_assets import OFFCORSS_BRAND, format_cop_price
from src.schemas import ColorInfo, ColorSwatch


def render_palette_cards(color_cv: ColorInfo) -> None:
    """Renderiza la paleta cromática real extraída por visión determinista."""
    swatches: List[ColorSwatch] = color_cv.paleta or [
        ColorSwatch(
            hex=color_cv.hex,
            nombre_aproximado=color_cv.nombre_aproximado,
            rgb=color_cv.rgb,
            porcentaje=color_cv.porcentaje_dominante,
        )
    ]

    for idx, swatch in enumerate(swatches):
        name_safe = html.escape(swatch.nombre_aproximado)
        hex_safe = html.escape(swatch.hex)
        badge = " · Principal" if idx == 0 else ""
        pct = max(0.0, min(100.0, swatch.porcentaje))
        st.markdown(
            f"""
            <div style="
                display:flex;
                align-items:center;
                gap:12px;
                padding:8px 12px;
                border:1px solid rgba(128,128,128,0.24);
                border-radius:10px;
                background:rgba(128,128,128,0.04);
                margin-bottom:8px;
            ">
                <div style="
                    width:34px;
                    height:34px;
                    border-radius:8px;
                    background:{hex_safe};
                    border:2px solid rgba(0,0,0,0.2);
                    flex-shrink:0;
                "></div>
                <div style="flex:1;min-width:0;line-height:1.3;">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                        <span style="font-weight:700;font-size:0.90rem;">{name_safe}{badge}</span>
                        <span style="font-weight:700;font-size:0.82rem;opacity:0.85;">{pct:.1f}%</span>
                    </div>
                    <div style="font-family:monospace;font-size:0.78rem;opacity:0.8;">
                        {hex_safe} · RGB({swatch.rgb[0]}, {swatch.rgb[1]}, {swatch.rgb[2]})
                    </div>
                    <div style="height:4px;border-radius:4px;background:rgba(128,128,128,0.18);margin-top:4px;overflow:hidden;">
                        <div style="width:{pct:.1f}%;height:100%;background:{hex_safe};"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chips(items: List[str], bg: str = "rgba(25,118,210,0.12)") -> None:
    """Renderiza etiquetas tipo chip con escape HTML completo."""
    if not items:
        st.caption("—")
        return
    bg_safe = html.escape(bg, quote=True)
    chips_html = " ".join(
        f'<span style="display:inline-block;padding:3px 10px;margin:2px 5px 4px 0;'
        f'border-radius:14px;background:{bg_safe};font-size:0.84rem;">'
        f"{html.escape(item)}</span>"
        for item in items
    )
    st.markdown(chips_html, unsafe_allow_html=True)


def render_severity_badge(severidad: str) -> str:
    """Genera un badge HTML de severidad (ALTA / MEDIA / BAJA)."""
    colors = {
        "ALTA": ("#D32F2F", "#FFEBEE"),
        "MEDIA": ("#ED6C02", "#FFF3E0"),
        "BAJA": ("#0288D1", "#E1F5FE"),
    }
    fg, bg = colors.get(severidad, ("#424242", "#EEEEEE"))
    return (
        f'<span style="background:{bg};color:{fg};font-weight:700;'
        f'padding:2px 8px;border-radius:12px;font-size:0.76rem;">{html.escape(severidad)}</span>'
    )


def build_offcorss_card_html(
    data_uri: str,
    eyebrow: str,
    title: str,
    price_regular: int,
    discount_pct: int = 0,
    sizes: Optional[List[str]] = None,
    show_sizes_bar: bool = True,
    show_quick_add: bool = True,
    badge_tag: str = "",
    highlight: bool = False,
) -> str:
    """Construye el HTML de una card inspirada en offcorss.com (100% fuentes locales)."""
    eyebrow_safe = html.escape((eyebrow or "MODA").upper())
    title_safe = html.escape(title or "Prenda Infantil OFFCORSS")
    uri_safe = html.escape(data_uri, quote=True)

    sale_price = (
        int(round(price_regular * (1.0 - discount_pct / 100.0) / 10.0) * 10)
        if discount_pct > 0
        else price_regular
    )
    price_now_str = format_cop_price(sale_price)
    price_old_str = format_cop_price(price_regular)

    discount_badge_html = ""
    if discount_pct > 0:
        discount_badge_html = (
            f'<div style="position:absolute;top:14px;left:0;background:{OFFCORSS_BRAND["red_sale"]};'
            f'color:#FFFFFF;font-size:12px;font-weight:700;padding:3px 10px;'
            f'border-radius:0 8px 8px 0;letter-spacing:0.2px;z-index:3;">-{discount_pct}%</div>'
        )

    tag_html = ""
    if badge_tag.strip():
        tag_html = (
            f'<div style="position:absolute;top:14px;right:10px;background:{OFFCORSS_BRAND["tag_green"]};'
            f'color:#FFFFFF;font-size:10px;font-weight:700;padding:3px 8px;'
            f'border-radius:6px;letter-spacing:0.4px;text-transform:uppercase;z-index:3;">'
            f"{html.escape(badge_tag.strip())}</div>"
        )

    sizes_html = ""
    if show_sizes_bar and sizes:
        pills = []
        for idx, sz in enumerate(sizes[:6]):
            is_active = idx == 0
            bg = OFFCORSS_BRAND["black"] if is_active else "rgba(255,255,255,0.92)"
            fg = "#FFFFFF" if is_active else OFFCORSS_BRAND["dark_gray"]
            pills.append(
                f'<span style="background:{bg};color:{fg};font-size:10px;font-weight:600;'
                f'padding:3px 7px;border-radius:999px;line-height:1;">{html.escape(sz)}</span>'
            )
        sizes_html = (
            '<div style="position:absolute;left:10px;right:48px;bottom:10px;'
            'display:flex;flex-wrap:wrap;gap:4px;z-index:3;">'
            + "".join(pills)
            + "</div>"
        )

    quick_add_html = ""
    if show_quick_add:
        quick_add_html = (
            '<div title="Compra rápida" style="position:absolute;right:10px;bottom:10px;'
            "width:32px;height:32px;border-radius:50%;background:rgba(255,255,255,0.94);"
            f'color:{OFFCORSS_BRAND["muted_gray"]};display:flex;align-items:center;'
            'justify-content:center;font-size:20px;font-weight:400;line-height:1;'
            'box-shadow:0 2px 6px rgba(0,0,0,0.08);z-index:3;">+</div>'
        )

    if discount_pct > 0:
        price_html = (
            f'<span style="font-size:15px;font-weight:600;color:{OFFCORSS_BRAND["red_sale"]};">'
            f"{price_now_str}</span>"
            f'<span style="font-size:13px;font-weight:400;color:{OFFCORSS_BRAND["muted_gray"]};'
            f'text-decoration:line-through;">{price_old_str}</span>'
        )
    else:
        price_html = (
            f'<span style="font-size:15px;font-weight:600;color:{OFFCORSS_BRAND["dark_gray"]};">'
            f"{price_now_str}</span>"
        )

    outline_style = (
        f"outline:2px solid {OFFCORSS_BRAND['yellow']};outline-offset:6px;border-radius:10px;"
        if highlight
        else ""
    )

    return f"""
    <div style="
        font-family:'Segoe UI',system-ui,-apple-system,Roboto,sans-serif;
        width:100%;
        max-width:276px;
        margin:0 auto;
        background:transparent;
        {outline_style}
    ">
        <div style="
            position:relative;
            width:100%;
            aspect-ratio:2 / 3;
            background:{OFFCORSS_BRAND['card_bg']};
            border-radius:8px;
            overflow:hidden;
        ">
            <img src="{uri_safe}" alt="{title_safe}" style="
                width:100%;
                height:100%;
                object-fit:cover;
                display:block;
            "/>
            {discount_badge_html}
            {tag_html}
            {sizes_html}
            {quick_add_html}
        </div>
        <div style="margin-top:8px;text-align:left;display:flex;flex-direction:column;gap:4px;">
            <div style="
                font-size:11px;
                font-weight:500;
                letter-spacing:0.5px;
                text-transform:uppercase;
                color:{OFFCORSS_BRAND['eyebrow_gray']};
                line-height:1.2;
            ">{eyebrow_safe}</div>
            <div title="{title_safe}" style="
                font-size:14px;
                font-weight:400;
                color:{OFFCORSS_BRAND['title_gray']};
                white-space:nowrap;
                overflow:hidden;
                text-overflow:ellipsis;
                line-height:1.35;
            ">{title_safe}</div>
            <div style="display:flex;align-items:baseline;gap:8px;margin-top:2px;">
                {price_html}
            </div>
        </div>
    </div>
    """


def render_offcorss_storefront_chrome(active_category: str = "CATÁLOGO") -> None:
    """Cabecera visual inspirada en offcorss.com (100% fuentes locales del sistema)."""
    cat_safe = html.escape(active_category.upper())
    st.markdown(
        f"""
        <div style="
            font-family:'Segoe UI',system-ui,-apple-system,Roboto,sans-serif;
            border:1px solid {OFFCORSS_BRAND['border_light']};
            border-radius:10px;
            overflow:hidden;
            margin-bottom:14px;
            background:#FFFFFF;
        ">
            <div style="
                background:{OFFCORSS_BRAND['tag_green']};
                color:#FFFFFF;
                text-align:center;
                font-size:11px;
                font-weight:600;
                letter-spacing:0.5px;
                padding:6px 12px;
            ">VISTA PREVIA EN VITRINA · ESTÁNDAR OFFCORSS.COM (CARD 2:3 · 800×1200 · #F1F1F3)</div>
            <div style="
                display:flex;
                align-items:center;
                justify-content:space-between;
                flex-wrap:wrap;
                gap:12px;
                padding:10px 16px;
                background:#FFFFFF;
            ">
                <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
                    <span style="
                        background:{OFFCORSS_BRAND['yellow']};
                        color:#000000;
                        font-weight:800;
                        font-size:15px;
                        letter-spacing:1px;
                        padding:3px 9px;
                        border-radius:6px;
                    ">OFFCORSS</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">BEBÉ</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">NIÑA</span>
                    <span style="font-size:12px;font-weight:600;color:#1A1A1A;">NIÑO</span>
                    <span style="font-size:12px;font-weight:700;color:#000000;border-bottom:2px solid {OFFCORSS_BRAND['yellow']};padding-bottom:2px;">{cat_safe}</span>
                </div>
                <span style="
                    background:{OFFCORSS_BRAND['yellow']};
                    color:#000000;
                    font-size:11px;
                    font-weight:700;
                    padding:4px 10px;
                    border-radius:999px;
                ">CATÁLOGO</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
