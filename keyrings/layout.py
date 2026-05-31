"""Compute letter x-positions with guaranteed minimum overlap."""
from __future__ import annotations
from keyrings.font_glyphs import GlyphInfo


def compute_layout(
    glyphs: list[GlyphInfo],
    scale: float,
    min_overlap_mm: float = 1.2,
) -> list[float]:
    """
    Return x-offsets in mm for each glyph.

    Uses typographic advance widths as the baseline, then pulls each letter
    leftward until it overlaps the previous letter by at least min_overlap_mm.
    min_overlap is measured on the *ink bounding boxes*, not the advance widths,
    so the shared region is real geometry — the slicer will see one fused solid.
    """
    if not glyphs:
        return []

    x_offsets_mm: list[float] = [0.0]

    for i in range(1, len(glyphs)):
        prev = glyphs[i - 1]
        curr = glyphs[i]

        # Typographic advance from previous glyph
        nominal = x_offsets_mm[i - 1] + prev.advance_width_units * scale

        if prev.shape is not None and curr.shape is not None:
            # bounds are in font units; x_offsets are in mm
            prev_right_mm = x_offsets_mm[i - 1] + prev.shape.bounds[2] * scale
            curr_left_mm  = nominal + curr.shape.bounds[0] * scale
            overlap_mm = prev_right_mm - curr_left_mm
            if overlap_mm < min_overlap_mm:
                nominal -= (min_overlap_mm - overlap_mm)

        x_offsets_mm.append(nominal)

    return x_offsets_mm


def layout_bounds_mm(glyphs: list[GlyphInfo], offsets: list[float], scale: float):
    """Return (min_x, min_y, max_x, max_y) in mm for the whole name."""
    xs, ys = [], []
    for g, ox in zip(glyphs, offsets):
        if g.shape is None:
            continue
        b = g.shape.bounds  # (minx, miny, maxx, maxy) in font units
        xs += [ox + b[0] * scale, ox + b[2] * scale]
        ys += [b[1] * scale, b[3] * scale]
    if not xs:
        return 0, 0, 0, 0
    return min(xs), min(ys), max(xs), max(ys)
