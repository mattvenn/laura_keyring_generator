"""Extract glyph outlines from TrueType fonts via fontTools."""
from __future__ import annotations
from dataclasses import dataclass
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen

BEZIER_STEPS = 16  # line segments per bezier curve


class _PolylinePen(BasePen):
    """Records all curves (quadratic and cubic) as approximated polylines."""

    def __init__(self, glyphset=None, steps: int = BEZIER_STEPS):
        super().__init__(glyphset)
        self.steps = steps
        self.contours: list[list[tuple[float, float]]] = []
        self._cur: list[tuple[float, float]] = []

    def _moveTo(self, pt):
        self._cur = [pt]

    def _lineTo(self, pt):
        self._cur.append(pt)

    def _curveToOne(self, pt1, pt2, pt3):
        x0, y0 = self._cur[-1]
        x1, y1 = pt1
        x2, y2 = pt2
        x3, y3 = pt3
        for i in range(1, self.steps + 1):
            t = i / self.steps
            u = 1.0 - t
            x = u**3*x0 + 3*u**2*t*x1 + 3*u*t**2*x2 + t**3*x3
            y = u**3*y0 + 3*u**2*t*y1 + 3*u*t**2*y2 + t**3*y3
            self._cur.append((x, y))

    def _qCurveToOne(self, pt1, pt2):
        # BasePen already decomposes multi-off-curve qCurveTo into single segments
        x0, y0 = self._cur[-1]
        x1, y1 = pt1
        x2, y2 = pt2
        for i in range(1, self.steps + 1):
            t = i / self.steps
            u = 1.0 - t
            x = u**2*x0 + 2*u*t*x1 + t**2*x2
            y = u**2*y0 + 2*u*t*y1 + t**2*y2
            self._cur.append((x, y))

    def _closePath(self):
        pts = self._cur[:]
        if pts and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) >= 3:
            self.contours.append(pts)
        self._cur = []

    def _endPath(self):
        if len(self._cur) >= 3:
            self.contours.append(self._cur[:])
        self._cur = []


def _signed_area(pts: list[tuple[float, float]]) -> float:
    """Shoelace formula: positive = CCW (outer), negative = CW (hole)."""
    n = len(pts)
    a = 0.0
    for i in range(n):
        j = (i + 1) % n
        a += pts[i][0] * pts[j][1]
        a -= pts[j][0] * pts[i][1]
    return a / 2.0


@dataclass
class GlyphInfo:
    char: str
    shape: object          # shapely Polygon/MultiPolygon or None
    advance_width_units: float
    upm: int


def load_font(path: str) -> TTFont:
    return TTFont(path)


def get_scale(font: TTFont, cap_height_mm: float) -> float:
    """Scale factor so that font_units * scale = mm."""
    upm = font["head"].unitsPerEm
    # Prefer OS/2 sCapHeight
    os2 = font.get("OS/2")
    cap_h = getattr(os2, "sCapHeight", 0) if os2 else 0
    if cap_h <= 0:
        # Measure from the 'H' glyph bounding box
        glyph_set = font.getGlyphSet()
        cmap = font.getBestCmap()
        if ord("H") in cmap:
            pen = _PolylinePen(glyphset=glyph_set)
            glyph_set[cmap[ord("H")]].draw(pen)
            if pen.contours:
                all_y = [y for c in pen.contours for _, y in c]
                cap_h = max(all_y) - min(all_y)
    if cap_h <= 0:
        cap_h = upm * 0.72  # reasonable fallback
    return cap_height_mm / cap_h


def extract_glyph(font: TTFont, char: str) -> GlyphInfo:
    """Return the shapely polygon and advance width for one character."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    upm = font["head"].unitsPerEm
    cmap = font.getBestCmap()
    glyph_set = font.getGlyphSet()

    code = ord(char)
    if code not in cmap:
        raise ValueError(f"Character {char!r} not in font cmap")

    glyph_name = cmap[code]
    glyph = glyph_set[glyph_name]
    advance_width = float(glyph.width)

    pen = _PolylinePen(glyphset=glyph_set)
    glyph.draw(pen)

    if not pen.contours:
        return GlyphInfo(char, None, advance_width, upm)

    outer, holes = [], []
    for contour in pen.contours:
        area = _signed_area(contour)
        try:
            poly = Polygon(contour).buffer(0)  # repairs self-intersections
        except Exception:
            continue
        # TrueType: outer contours are CW (negative shoelace area in Y-up coords)
        if area < 0:
            outer.append(poly)
        else:
            holes.append(poly)

    if not outer:
        return GlyphInfo(char, None, advance_width, upm)

    shape = unary_union(outer)
    if holes:
        shape = shape.difference(unary_union(holes))

    if shape.is_empty:
        return GlyphInfo(char, None, advance_width, upm)

    return GlyphInfo(char, shape, advance_width, upm)
