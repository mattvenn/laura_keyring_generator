#!/usr/bin/env python3
"""
Name keyring generator: solid base tablet with raised letters.

All critical dimensions live in config.toml.

Usage:
  python generate.py Alice
  python generate.py --names-file names.txt
  python generate.py --config my_settings.toml Alice
"""

import argparse
import math
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import trimesh.boolean
import trimesh.creation
from trimesh.creation import triangulate_polygon as _tri_poly
from shapely.affinity import scale as sa_scale, translate as sa_translate
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry import box as sbox

from keyrings.font_glyphs import load_font, get_scale, extract_glyph


# ── 2-D shape helpers ─────────────────────────────────────────────────────────

def rounded_rect(x0, y0, x1, y1, r, res=32):
    """
    Rounded rectangle via Minkowski sum: shrink the rect by r on each side,
    then buffer by r with round joins.  Gives quarter-circle corners of radius r.
    """
    return sbox(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, resolution=res)


def make_star(outer_r, inner_r, hole_d, rounding, res=48):
    """
    5-pointed star centred at the origin, with gently rounded corners and a
    central through-hole.

    Rounding is applied via the morphological opening trick (erode then dilate),
    which softens both the sharp outer tips and the concave inner valleys.
    """
    n = 5
    pts = []
    for i in range(2 * n):
        angle = math.pi / n * i - math.pi / 2 - math.pi / 10  # two tips symmetric about x-axis
        r = outer_r if i % 2 == 0 else inner_r
        pts.append((r * math.cos(angle), r * math.sin(angle)))

    star = Polygon(pts)
    if rounding > 0:
        star = star.buffer(-rounding, resolution=res).buffer(rounding, resolution=res)
    if hole_d > 0:
        star = star.difference(Point(0, 0).buffer(hole_d / 2, resolution=res))
    return star


# ── 3-D extrusion ─────────────────────────────────────────────────────────────

def _extrude(shape, height):
    """Extrude a Polygon or MultiPolygon into a closed trimesh solid."""
    if isinstance(shape, MultiPolygon):
        parts = [trimesh.creation.extrude_polygon(p, height)
                 for p in shape.geoms if not p.is_empty]
        if not parts:
            raise ValueError("Empty MultiPolygon — nothing to extrude")
        return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    return trimesh.creation.extrude_polygon(shape, height)


# ── chamfered extrusion ───────────────────────────────────────────────────────

def _resample_ring(coords, n: int) -> np.ndarray:
    """Resample a closed 2-D ring to n equally-spaced points by arc length."""
    pts = np.array(list(coords), dtype=float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    diffs = np.roll(pts, -1, axis=0) - pts
    segs  = np.linalg.norm(diffs, axis=1)
    cum   = np.concatenate([[0.0], np.cumsum(segs)])
    total = cum[-1]
    targets = np.linspace(0.0, total, n, endpoint=False)
    result  = np.empty((n, 2), dtype=float)
    for k, t in enumerate(targets):
        idx = int(np.clip(int(np.searchsorted(cum, t, side="right")) - 1, 0, len(pts) - 1))
        alpha = float((t - cum[idx]) / (cum[idx + 1] - cum[idx])) if cum[idx + 1] > cum[idx] else 0.0
        result[k] = pts[idx] + alpha * diffs[idx]
    return result


def _extrude_beveled(shape: Polygon, height: float, bevel: float, n_pts: int = 128) -> trimesh.Trimesh:
    """
    Extrude a convex Polygon with 45° chamfers at the top and bottom edges.

    The bevel removes a triangular prism of (bevel × bevel) cross-section from
    each edge: at Z=0 the footprint is the inner shape (shrunk by bevel), at
    Z=bevel it expands to the full outer shape, then narrows back to the inner
    shape at Z=height.

    Four vertex rings (each n_pts wide):
      A  inner @ Z=0          (indices   0 ..   n-1)
      B  outer @ Z=bevel      (indices   n ..  2n-1)
      C  outer @ Z=ht-bevel   (indices  2n ..  3n-1)
      D  inner @ Z=height     (indices  3n ..  4n-1)
    """
    if bevel <= 0 or 2 * bevel >= height:
        return _extrude(shape, height)
    inner = shape.buffer(-bevel)
    if inner.is_empty or not isinstance(inner, Polygon):
        return _extrude(shape, height)

    n  = n_pts
    ht = height
    bv = bevel

    outer_pts = _resample_ring(shape.exterior.coords, n)
    inner_pts = _resample_ring(inner.exterior.coords, n)

    A = np.column_stack([inner_pts, np.zeros(n)])
    B = np.column_stack([outer_pts, np.full(n, bv)])
    C = np.column_stack([outer_pts, np.full(n, ht - bv)])
    D = np.column_stack([inner_pts, np.full(n, ht)])

    verts = np.vstack([A, B, C, D])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i,      j,      n+j],    [i,      n+j,    n+i]]     # bottom bevel wall
        faces += [[n+i,    n+j,    2*n+j],  [n+i,    2*n+j,  2*n+i]]   # middle wall
        faces += [[2*n+i,  2*n+j,  3*n+j],  [2*n+i,  3*n+j,  3*n+i]]  # top bevel wall

    # Earcut caps — correct for any polygon shape (convex or non-convex).
    # The global winding flip below converts the earcut CCW triangles so that:
    #   bottom cap → CW → downward normal (outward for a bottom face)
    #   top cap    → CCW → upward normal (outward for a top face)
    # We pre-flip the top cap faces so the global flip restores them to CCW.
    cap_v, cap_f = _tri_poly(Polygon(inner_pts.tolist()), engine='earcut')
    diff_sq = ((cap_v[:, np.newaxis, :] - inner_pts[np.newaxis, :, :]) ** 2).sum(axis=2)
    nn = np.argmin(diff_sq, axis=1)  # earcut vertex → A/D ring index
    for cf in cap_f:
        g = nn[cf]
        faces.append([int(g[0]), int(g[1]), int(g[2])])           # bottom: earcut order
        gd = g + 3 * n
        faces.append([int(gd[0]), int(gd[2]), int(gd[1])])        # top: pre-flipped

    f = np.array(faces, dtype=np.int64)
    f[:, [1, 2]] = f[:, [2, 1]]   # global flip → outward normals on all faces
    return trimesh.Trimesh(vertices=verts, faces=f, process=True)


def _bevel_hole_cutter(circle: Polygon, height: float, bevel: float, n_pts: int = 64) -> trimesh.Trimesh:
    """
    Solid cylinder that widens by bevel mm at each end.  Subtract from a solid
    to create a countersunk (bevelled) through-hole.

    Cross-section by height:
      Z = 0        →  radius + bevel  (wide entry)
      Z = bevel    →  radius          (normal)
      Z = ht-bevel →  radius          (normal)
      Z = height   →  radius + bevel  (wide exit)
    """
    if bevel <= 0 or 2 * bevel >= height:
        return _extrude(circle, height)
    big = circle.buffer(bevel)
    n, ht, bv = n_pts, height, bevel
    big_pts    = _resample_ring(big.exterior.coords, n)
    normal_pts = _resample_ring(circle.exterior.coords, n)

    # A: big at Z=0 · B: normal at Z=bv · C: normal at Z=ht-bv · D: big at Z=ht
    A = np.column_stack([big_pts,    np.zeros(n)])
    B = np.column_stack([normal_pts, np.full(n, bv)])
    C = np.column_stack([normal_pts, np.full(n, ht - bv)])
    D = np.column_stack([big_pts,    np.full(n, ht)])
    verts = np.vstack([A, B, C, D])

    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i,      j,      n+j],    [i,      n+j,    n+i]]
        faces += [[n+i,    n+j,    2*n+j],  [n+i,    2*n+j,  2*n+i]]
        faces += [[2*n+i,  2*n+j,  3*n+j],  [2*n+i,  3*n+j,  3*n+i]]

    cap_v, cap_f = _tri_poly(Polygon(big_pts.tolist()), engine='earcut')
    diff_sq = ((cap_v[:, np.newaxis, :] - big_pts[np.newaxis, :, :]) ** 2).sum(axis=2)
    nn = np.argmin(diff_sq, axis=1)
    for cf in cap_f:
        g = nn[cf]
        faces.append([int(g[0]), int(g[1]), int(g[2])])
        gd = g + 3 * n
        faces.append([int(gd[0]), int(gd[2]), int(gd[1])])

    f = np.array(faces, dtype=np.int64)
    f[:, [1, 2]] = f[:, [2, 1]]
    mesh = trimesh.Trimesh(vertices=verts, faces=f, process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


# ── layout (simple typographic advance widths) ────────────────────────────────

def layout_offsets(glyphs, scale):
    """Place letters left-to-right using standard advance widths — no adjustments."""
    offsets, x = [], 0.0
    for g in glyphs:
        offsets.append(x)
        x += g.advance_width_units * scale
    return offsets


# ── solid builder ─────────────────────────────────────────────────────────────

def build_keyring(glyphs, offsets, cfg, scale):
    """
    Construct the complete keyring solid:

      Z = 0 … block_thickness           → base block (rounded rectangle)
      Z = block_thickness … +letter_mm  → letter extrusions proud of the block
      Z = 0 … block_thickness + 0.5     → star attachment (slightly proud)

    Returns a single watertight trimesh.Trimesh.
    """
    bc = cfg["block"]
    lc = cfg["letters"]
    sc = cfg["star"]

    bt    = bc["thickness_mm"]
    bd    = bc["border_mm"]
    cr    = bc["corner_radius_mm"]
    bv    = bc.get("bevel_mm", 0.0)
    lt    = lc["extrusion_mm"]
    s_or  = sc["outer_radius_mm"]
    s_ir  = s_or * 0.382          # classic pentagram inner-radius ratio
    s_hd  = sc["hole_diameter_mm"]
    s_rnd = sc["corner_rounding_mm"]
    s_hab = sc["height_above_block_mm"]
    side  = sc.get("side", "left")

    # ── glyph footprints in mm ─────────────────────────────────────────────────
    placed = []
    for g, ox in zip(glyphs, offsets):
        if g.shape is None:
            placed.append(None)
            continue
        s = sa_scale(g.shape, xfact=scale, yfact=scale, origin=(0, 0))
        placed.append(sa_translate(s, xoff=ox))

    xs = [c for s in placed if s for c in (s.bounds[0], s.bounds[2])]
    ys = [c for s in placed if s for c in (s.bounds[1], s.bounds[3])]
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)

    # ── base block ─────────────────────────────────────────────────────────────
    blk_x0, blk_x1 = bx0 - bd, bx1 + bd
    blk_y0, blk_y1 = by0 - bd, by1 + bd
    blk_shape = rounded_rect(blk_x0, blk_y0, blk_x1, blk_y1, cr)
    meshes = [_extrude_beveled(blk_shape, bt, bv)]

    # ── letter extrusions (sit on top of block) ────────────────────────────────
    for ps in placed:
        if ps is None:
            continue
        m = _extrude(ps, lt)
        m.apply_translation([0, 0, bt])
        meshes.append(m)

    # ── star ───────────────────────────────────────────────────────────────────
    # Build star without hole so we can bevel the exterior, then subtract a
    # bevelled hole cutter for chamfered edges on both perimeter and through-hole.
    star_no_hole = make_star(s_or, s_ir, 0.0, s_rnd)
    sb  = star_no_hole.bounds
    cy  = (blk_y0 + blk_y1) / 2
    cx  = (blk_x0 + 2.0 - sb[2]) if side == "left" else (blk_x1 - 2.0 - sb[0])
    star_z = bt + s_hab

    star_placed = sa_translate(star_no_hole, xoff=cx, yoff=cy)
    star_solid  = _extrude_beveled(star_placed, star_z, bv)
    hole_circle = Point(cx, cy).buffer(s_hd / 2, resolution=48)
    hole_cutter = _bevel_hole_cutter(hole_circle, star_z, bv)
    star_mesh   = trimesh.boolean.difference([star_solid, hole_cutter], engine="manifold")
    meshes.append(star_mesh)

    # ── boolean union ──────────────────────────────────────────────────────────
    print(f"    Unioning {len(meshes)} mesh(es)…")
    result = meshes[0]
    for m in meshes[1:]:
        result = trimesh.boolean.union([result, m], engine="manifold")

    return result


# ── SVG preview (top-down footprint view) ────────────────────────────────────

_PAD    = 6.0
_PXPMM  = 8.0
_COLORS = ["#e74c3c","#3498db","#2ecc71","#f39c12",
           "#9b59b6","#1abc9c","#e67e22","#34495e"]


def _px(v):
    return v * _PXPMM


def _ring_d(coords, x_off, y_flip):
    pts = list(coords)
    if pts and pts[0] == pts[-1]:
        pts = pts[:-1]
    if not pts:
        return ""
    d = [f"M {_px(pts[0][0] + x_off):.1f} {_px(y_flip - pts[0][1]):.1f}"]
    for p in pts[1:]:
        d.append(f"L {_px(p[0] + x_off):.1f} {_px(y_flip - p[1]):.1f}")
    d.append("Z")
    return " ".join(d)


def _shape_d(shape, x_off, y_flip):
    polys = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    parts = []
    for poly in polys:
        parts.append(_ring_d(poly.exterior.coords, x_off, y_flip))
        for interior in poly.interiors:
            parts.append(_ring_d(interior.coords, x_off, y_flip))
    return " ".join(parts)


def render_preview(glyphs, offsets, scale, cfg, name, out_path):
    """Write a top-down footprint SVG: block (grey) + letters (coloured) + star (gold)."""
    bc = cfg["block"]
    sc = cfg["star"]

    # Recompute shapes (same logic as build_keyring, no side-effects)
    placed = []
    for g, ox in zip(glyphs, offsets):
        if g.shape is None:
            placed.append(None)
            continue
        s = sa_scale(g.shape, xfact=scale, yfact=scale, origin=(0, 0))
        placed.append(sa_translate(s, xoff=ox))

    xs = [c for s in placed if s for c in (s.bounds[0], s.bounds[2])]
    ys = [c for s in placed if s for c in (s.bounds[1], s.bounds[3])]
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)

    bd, cr = bc["border_mm"], bc["corner_radius_mm"]
    blk_x0, blk_x1 = bx0 - bd, bx1 + bd
    blk_y0, blk_y1 = by0 - bd, by1 + bd
    blk_shape = rounded_rect(blk_x0, blk_y0, blk_x1, blk_y1, cr)

    s_or  = sc["outer_radius_mm"]
    star  = make_star(s_or, s_or * 0.382, sc["hole_diameter_mm"], sc["corner_rounding_mm"])
    sb    = star.bounds
    cy    = (blk_y0 + blk_y1) / 2
    side  = sc.get("side", "left")
    cx    = (blk_x0 + 2.0 - sb[2]) if side == "left" else (blk_x1 - 2.0 - sb[0])
    star_placed = sa_translate(star, xoff=cx, yoff=cy)

    # Canvas bounds (world coords)
    all_shapes = [blk_shape, star_placed] + [s for s in placed if s]
    all_xs = [c for s in all_shapes for c in (s.bounds[0], s.bounds[2])]
    all_ys = [c for s in all_shapes for c in (s.bounds[1], s.bounds[3])]
    cvx0 = min(all_xs) - _PAD
    cvx1 = max(all_xs) + _PAD
    cvy0 = min(all_ys) - _PAD
    cvy1 = max(all_ys) + _PAD

    w_px, h_px = _px(cvx1 - cvx0), _px(cvy1 - cvy0)
    x_off  = -cvx0    # world_x + x_off → canvas x before px scaling
    y_flip = cvy1     # canvas_y = _px(y_flip - world_y)

    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": f"{w_px:.0f}", "height": f"{h_px:.0f}",
        "viewBox": f"0 0 {w_px:.0f} {h_px:.0f}",
    })
    ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "#f5f5f5"})

    # Block (grey tablet)
    ET.SubElement(root, "path", {
        "d": _shape_d(blk_shape, x_off, y_flip),
        "fill": "#c8d4e8", "stroke": "#6080a8", "stroke-width": "1.5",
    })

    # Star (gold)
    ET.SubElement(root, "path", {
        "d": _shape_d(star_placed, x_off, y_flip),
        "fill": "#f0c040", "fill-opacity": "0.85",
        "stroke": "#a08000", "stroke-width": "1.5", "fill-rule": "evenodd",
    })

    # Font baseline
    ET.SubElement(root, "line", {
        "x1": "0", "y1": f"{_px(y_flip):.1f}",
        "x2": f"{w_px:.0f}", "y2": f"{_px(y_flip):.1f}",
        "stroke": "#aaa", "stroke-width": "0.5", "stroke-dasharray": "3,3",
    })

    # Letters
    for i, (g, ps) in enumerate(zip(glyphs, placed)):
        if ps is None:
            continue
        col = _COLORS[i % len(_COLORS)]
        ET.SubElement(root, "path", {
            "d": _shape_d(ps, x_off, y_flip),
            "fill": col, "fill-opacity": "0.7",
            "stroke": col, "stroke-width": "0.8", "fill-rule": "evenodd",
        })

    # Scale bar (10 mm) — bottom-left of canvas
    bx0_px = _px(_PAD)
    bx1_px = bx0_px + _px(10.0)
    by_px  = h_px - _px(_PAD * 0.6)
    ET.SubElement(root, "line", {
        "x1": f"{bx0_px:.0f}", "y1": f"{by_px:.0f}",
        "x2": f"{bx1_px:.0f}", "y2": f"{by_px:.0f}",
        "stroke": "#555", "stroke-width": "2",
    })
    ET.SubElement(root, "text", {
        "x": f"{(bx0_px+bx1_px)/2:.0f}", "y": f"{by_px - 4:.0f}",
        "text-anchor": "middle", "font-family": "monospace",
        "font-size": "11", "fill": "#555",
    }).text = "10 mm"

    # Title
    ET.SubElement(root, "text", {
        "x": f"{w_px/2:.0f}", "y": f"{h_px - 4:.0f}",
        "text-anchor": "middle", "font-family": "sans-serif",
        "font-size": "13", "fill": "#888",
    }).text = f'"{name}" — top-down view'

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    with open(out_path, "wb") as f:
        tree.write(f, xml_declaration=True, encoding="utf-8")


# ── per-name pipeline ─────────────────────────────────────────────────────────

def process_name(name, font, scale, cfg, out_dir):
    glyphs = []
    for ch in name:
        try:
            g = extract_glyph(font, ch)
        except ValueError as exc:
            print(f"    WARN — {exc}, skipping {ch!r}")
            continue
        info = (
            f"  bounds {tuple(round(v*scale,2) for v in g.shape.bounds)} mm"
            if g.shape else "  no ink"
        )
        print(f"    {ch!r}{info}")
        glyphs.append(g)

    if not any(g.shape for g in glyphs):
        raise ValueError("no renderable glyphs found")

    offsets = layout_offsets(glyphs, scale)

    svg_path = out_dir / f"{name}_preview.svg"
    render_preview(glyphs, offsets, scale, cfg, name, str(svg_path))
    print(f"  SVG → {svg_path}")

    mesh = build_keyring(glyphs, offsets, cfg, scale)
    stl_path = out_dir / f"{name}.stl"
    mesh.export(str(stl_path))
    wt = "watertight" if mesh.is_watertight else "NOT watertight ⚠"
    print(f"  STL → {stl_path}  [{wt}, {len(mesh.faces):,} faces]")
    if not mesh.is_watertight:
        raise RuntimeError("mesh not watertight")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Keyring generator: solid tablet with raised letters",
    )
    parser.add_argument("name", nargs="?", help="Single name to render")
    parser.add_argument("--names-file", metavar="FILE", help="Text file, one name per line")
    parser.add_argument("--config", default="config.toml", metavar="FILE",
                        help="Config file (default: config.toml)")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)

    names: list[str] = []
    if args.names_file:
        lines = Path(args.names_file).read_text(encoding="utf-8").splitlines()
        names += [ln.strip() for ln in lines if ln.strip()]
    if args.name:
        names.append(args.name)
    if not names:
        parser.error("provide a name argument or --names-file")

    font_path = cfg["font"]["path"]
    if not font_path:
        sys.exit("Set font.path in config.toml before running.")

    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Font:  {font_path}")
    font  = load_font(font_path)
    scale = get_scale(font, cfg["font"]["cap_height_mm"])
    print(f"Scale: {scale:.5f} mm/unit  (cap → {cfg['font']['cap_height_mm']} mm)\n")

    errors: list[str] = []
    for name in names:
        print(f"{'─'*48}\n  \"{name}\"")
        try:
            process_name(name, font, scale, cfg, out_dir)
        except Exception as exc:
            print(f"  FAILED: {exc}")
            errors.append(f"{name}: {exc}")
        print()

    print(f"{'─'*48}")
    print(f"Done. {len(names) - len(errors)}/{len(names)} succeeded.")
    for e in errors:
        print(f"  • {e}")


if __name__ == "__main__":
    main()
