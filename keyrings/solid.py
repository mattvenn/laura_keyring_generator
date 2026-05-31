"""Build 3-D letter meshes and boolean-union them with trimesh + manifold3d."""
from __future__ import annotations
import math
import trimesh
import trimesh.boolean
import trimesh.creation
import numpy as np
from shapely.affinity import scale as sa_scale, translate as sa_translate
from shapely.geometry import MultiPolygon, Polygon, Point

from keyrings.font_glyphs import GlyphInfo


# ── per-letter solid ──────────────────────────────────────────────────────────

def _extrude_shape(shape, height_mm: float) -> trimesh.Trimesh:
    """Extrude a shapely Polygon or MultiPolygon into a closed mesh."""
    if isinstance(shape, MultiPolygon):
        parts = [trimesh.creation.extrude_polygon(p, height_mm)
                 for p in shape.geoms if not p.is_empty]
        if not parts:
            raise ValueError("Empty MultiPolygon")
        if len(parts) == 1:
            return parts[0]
        # Non-overlapping parts of same glyph (e.g. 'i' dot + stem):
        # concatenate — slicers handle multi-shell meshes fine.
        return trimesh.util.concatenate(parts)
    return trimesh.creation.extrude_polygon(shape, height_mm)


def _letter_mesh(
    glyph: GlyphInfo,
    x_offset_mm: float,
    height_mm: float,
    scale: float,
    y_total_mm: float = 0.0,   # y_shift_mm + y_offset_mm combined
) -> trimesh.Trimesh | None:
    """Scale, translate, and extrude one glyph."""
    if glyph.shape is None or glyph.shape.is_empty:
        return None
    scaled = sa_scale(glyph.shape, xfact=scale, yfact=scale, origin=(0, 0))
    placed = sa_translate(scaled, xoff=x_offset_mm, yoff=y_total_mm)
    return _extrude_shape(placed, height_mm)


# ── keyring attachment: 5-pointed star ───────────────────────────────────────

def _make_star_shape(outer_r: float, inner_r: float, hole_d: float) -> object:
    """5-pointed star with a circular hole, centred at the origin."""
    n = 5
    pts = []
    for i in range(2 * n):
        # Start with tip pointing up (-π/2), alternate outer/inner vertices
        angle = math.pi / n * i - math.pi / 2
        r = outer_r if i % 2 == 0 else inner_r
        pts.append((r * math.cos(angle), r * math.sin(angle)))
    star = Polygon(pts)
    hole = Point(0, 0).buffer(hole_d / 2)
    return star.difference(hole)


def _keyring_star(
    x_anchor_mm: float,
    y_center_mm: float,
    z_mm: float,
    outer_r: float = 8.0,
    hole_d: float = 5.0,
    overlap: float = 2.0,
    side: str = "left",
) -> trimesh.Trimesh:
    """
    Extrude a 5-pointed star at the left or right end of the name.

    x_anchor_mm: leftmost (side='left') or rightmost (side='right') ink edge.
    y_center_mm: vertical centre of the star in world space.
    overlap: how many mm the star tip overlaps into the nearest letter.
    """
    inner_r = outer_r * 0.382   # classic pentagram ratio
    star_shape = _make_star_shape(outer_r, inner_r, hole_d)
    b = star_shape.bounds        # (minx, miny, maxx, maxy) at origin

    if side == "left":
        # Right-most extent of star sits at x_anchor + overlap
        cx = x_anchor_mm + overlap - b[2]
    else:
        # Left-most extent of star sits at x_anchor - overlap
        cx = x_anchor_mm - overlap - b[0]

    positioned = sa_translate(star_shape, xoff=cx, yoff=y_center_mm)
    return trimesh.creation.extrude_polygon(positioned, z_mm)


# ── public API ────────────────────────────────────────────────────────────────

def build_keyring_solid(
    glyphs: list[GlyphInfo],
    x_offsets_mm: list[float],
    heights_mm: list[float],
    y_offsets_mm: list[float],
    scale: float,
    keyring_side: str = "left",  # "left", "right", or "none"
) -> trimesh.Trimesh:
    """
    Build the complete fused keyring solid.

    Steps:
      1. Compute y_shift so the lowest ink sits at Y = 0 before y_offsets.
      2. Extrude each letter to its individual height at its y position.
      3. Boolean-union all letter meshes.
      4. Optionally attach a 5-pointed star keyring loop.
    """
    # ── Y baseline shift (normalise so minimum ink → Y = 0 before offsets) ───
    min_y_units = 0.0
    for g in glyphs:
        if g.shape is not None:
            min_y_units = min(min_y_units, g.shape.bounds[1])
    y_shift_mm = -min_y_units * scale

    # ── letter meshes (each with its own y offset) ────────────────────────────
    meshes: list[trimesh.Trimesh] = []
    for g, ox, h, yo in zip(glyphs, x_offsets_mm, heights_mm, y_offsets_mm):
        m = _letter_mesh(g, ox, h, scale, y_total_mm=y_shift_mm + yo)
        if m is not None:
            meshes.append(m)

    if not meshes:
        raise ValueError("No renderable glyphs found")

    print(f"  Unioning {len(meshes)} letter mesh(es)…")
    result = meshes[0]
    for m in meshes[1:]:
        result = trimesh.boolean.union([result, m], engine="manifold")

    # ── 5-pointed star keyring attachment ─────────────────────────────────────
    if keyring_side != "none":
        if keyring_side == "left":
            for idx, (g, ox, yo) in enumerate(
                zip(glyphs, x_offsets_mm, y_offsets_mm)
            ):
                if g.shape is not None:
                    x_anchor = ox + g.shape.bounds[0] * scale
                    # Vertical centre of this letter in world space
                    y_lo = y_shift_mm + yo + g.shape.bounds[1] * scale
                    y_hi = y_shift_mm + yo + g.shape.bounds[3] * scale
                    y_center = (y_lo + y_hi) / 2
                    star_z = heights_mm[idx]
                    break
        else:
            pairs = list(zip(
                reversed(glyphs),
                reversed(x_offsets_mm),
                reversed(y_offsets_mm),
                reversed(heights_mm),
            ))
            for idx2, (g, ox, yo, h) in enumerate(pairs):
                if g.shape is not None:
                    x_anchor = ox + g.shape.bounds[2] * scale
                    y_lo = y_shift_mm + yo + g.shape.bounds[1] * scale
                    y_hi = y_shift_mm + yo + g.shape.bounds[3] * scale
                    y_center = (y_lo + y_hi) / 2
                    star_z = h
                    break

        star = _keyring_star(
            x_anchor, y_center, star_z,
            outer_r=8.0, hole_d=5.0, overlap=2.0, side=keyring_side,
        )
        result = trimesh.boolean.union([result, star], engine="manifold")

    return result
