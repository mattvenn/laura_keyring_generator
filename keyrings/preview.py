"""Render an SVG preview showing letter outlines, positions, and overlaps."""
from __future__ import annotations
import xml.etree.ElementTree as ET
from shapely.affinity import scale as sa_scale, translate as sa_translate
from shapely.geometry import MultiPolygon

from keyrings.font_glyphs import GlyphInfo

_PALETTE = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12",
    "#9b59b6", "#1abc9c", "#e67e22", "#34495e",
]

PAD_MM = 5.0
PX_PER_MM = 8.0


def _mm2px(v: float) -> float:
    return v * PX_PER_MM


def _shape_to_path(shape, x_off_mm: float, y_off_mm: float,
                   scale: float, y_flip: float) -> str:
    """
    Scale and translate a glyph shape then produce an SVG path d-string.
    y_off_mm = y_shift_mm + per-letter y_offset (both in mm, already combined).
    """
    scaled = sa_scale(shape, xfact=scale, yfact=scale, origin=(0, 0))
    placed = sa_translate(scaled, xoff=x_off_mm, yoff=y_off_mm)

    def ring_to_d(coords) -> str:
        pts = list(coords)
        if pts and pts[0] == pts[-1]:
            pts = pts[:-1]
        if not pts:
            return ""
        parts = [f"M {_mm2px(pts[0][0]):.2f} {_mm2px(y_flip - pts[0][1]):.2f}"]
        for p in pts[1:]:
            parts.append(f"L {_mm2px(p[0]):.2f} {_mm2px(y_flip - p[1]):.2f}")
        parts.append("Z")
        return " ".join(parts)

    polys = list(placed.geoms) if isinstance(placed, MultiPolygon) else [placed]
    d_parts = []
    for poly in polys:
        d_parts.append(ring_to_d(poly.exterior.coords))
        for interior in poly.interiors:
            d_parts.append(ring_to_d(interior.coords))
    return " ".join(d_parts)


def render_svg_preview(
    glyphs: list[GlyphInfo],
    x_offsets_mm: list[float],
    y_offsets_mm: list[float],
    scale: float,
    name: str,
    output_path: str,
) -> None:
    """Write an SVG preview of the letter layout."""
    # Baseline shift so the lowest descender sits at Y=0
    min_y_units = min(
        (g.shape.bounds[1] for g in glyphs if g.shape is not None),
        default=0.0,
    )
    y_shift_mm = -min_y_units * scale

    # Effective Y offset per letter (shift + individual offset)
    y_eff = [y_shift_mm + yo for yo in y_offsets_mm]

    # Overall canvas bounds in mm
    min_x_mm = min(
        ox + g.shape.bounds[0] * scale
        for g, ox in zip(glyphs, x_offsets_mm) if g.shape is not None
    )
    max_x_mm = max(
        ox + g.shape.bounds[2] * scale
        for g, ox in zip(glyphs, x_offsets_mm) if g.shape is not None
    )
    min_y_mm = min(
        ye + g.shape.bounds[1] * scale
        for g, ye in zip(glyphs, y_eff) if g.shape is not None
    )
    max_y_mm = max(
        ye + g.shape.bounds[3] * scale
        for g, ye in zip(glyphs, y_eff) if g.shape is not None
    )

    w_mm = (max_x_mm - min_x_mm) + 2 * PAD_MM
    h_mm = (max_y_mm - min_y_mm) + 2 * PAD_MM
    w_px = _mm2px(w_mm)
    h_px = _mm2px(h_mm)

    x_origin = PAD_MM - min_x_mm   # shift so min_x maps to PAD_MM
    y_flip   = max_y_mm + PAD_MM   # SVG y=0 is at this world y

    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": f"{w_px:.0f}",
        "height": f"{h_px:.0f}",
        "viewBox": f"0 0 {w_px:.0f} {h_px:.0f}",
    })

    ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "#fafafa"})

    # Baseline guide (world Y = 0 after y_shift, before individual offsets)
    baseline_y_px = _mm2px(y_flip - y_shift_mm)
    ET.SubElement(root, "line", {
        "x1": "0", "y1": f"{baseline_y_px:.1f}",
        "x2": f"{w_px:.0f}", "y2": f"{baseline_y_px:.1f}",
        "stroke": "#cccccc", "stroke-width": "1", "stroke-dasharray": "4,4",
    })

    # Per-letter shapes and X-overlap bands
    for i, (g, ox, ye) in enumerate(zip(glyphs, x_offsets_mm, y_eff)):
        color = _PALETTE[i % len(_PALETTE)]
        ox_shifted = ox + x_origin

        if g.shape is not None:
            d = _shape_to_path(g.shape, ox_shifted, ye, scale, y_flip)
            if d:
                ET.SubElement(root, "path", {
                    "d": d,
                    "fill": color,
                    "fill-opacity": "0.35",
                    "stroke": color,
                    "stroke-width": "1.5",
                    "fill-rule": "evenodd",
                })

        # Overlap band with the next letter
        if i < len(glyphs) - 1 and g.shape is not None:
            ng = glyphs[i + 1]
            nox = x_offsets_mm[i + 1]
            if ng.shape is not None:
                prev_right = ox + g.shape.bounds[2] * scale
                next_left  = nox + ng.shape.bounds[0] * scale
                if prev_right > next_left:
                    bx1 = _mm2px(next_left + x_origin)
                    bx2 = _mm2px(prev_right + x_origin)
                    ET.SubElement(root, "rect", {
                        "x": f"{bx1:.1f}",
                        "y": f"{_mm2px(y_flip - max_y_mm):.1f}",
                        "width": f"{bx2 - bx1:.1f}",
                        "height": f"{_mm2px(max_y_mm - min_y_mm):.1f}",
                        "fill": "rgba(255,0,0,0.12)",
                        "stroke": "rgba(200,0,0,0.4)",
                        "stroke-width": "0.5",
                        "stroke-dasharray": "3,3",
                    })

    # Letter labels
    for i, (g, ox, ye) in enumerate(zip(glyphs, x_offsets_mm, y_eff)):
        if g.shape is None:
            continue
        cx_mm = ox + (g.shape.bounds[0] + g.shape.bounds[2]) / 2 * scale + x_origin
        # Place label just above the letter's top
        label_y_px = _mm2px(y_flip - (ye + g.shape.bounds[3] * scale)) - 4
        ET.SubElement(root, "text", {
            "x": f"{_mm2px(cx_mm):.1f}",
            "y": f"{label_y_px:.1f}",
            "text-anchor": "middle",
            "font-family": "monospace",
            "font-size": "11",
            "fill": _PALETTE[i % len(_PALETTE)],
        }).text = g.char

    # Scale bar (10 mm)
    bar_x0 = _mm2px(x_origin)
    bar_y  = h_px - _mm2px(PAD_MM * 0.5)
    bar_x1 = bar_x0 + _mm2px(10.0)
    ET.SubElement(root, "line", {
        "x1": f"{bar_x0:.0f}", "y1": f"{bar_y:.0f}",
        "x2": f"{bar_x1:.0f}", "y2": f"{bar_y:.0f}",
        "stroke": "#555", "stroke-width": "2",
    })
    ET.SubElement(root, "text", {
        "x": f"{(bar_x0+bar_x1)/2:.0f}", "y": f"{bar_y - 4:.0f}",
        "text-anchor": "middle", "font-family": "monospace",
        "font-size": "11", "fill": "#555",
    }).text = "10 mm"

    ET.SubElement(root, "text", {
        "x": f"{w_px / 2:.0f}", "y": f"{h_px - 4:.0f}",
        "text-anchor": "middle",
        "font-family": "sans-serif", "font-size": "13", "fill": "#888",
    }).text = f'"{name}" — red bands = overlap regions'

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    with open(output_path, "wb") as f:
        tree.write(f, xml_declaration=True, encoding="utf-8")
