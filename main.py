#!/usr/bin/env python3
"""
Name keyring generator — Step 1: pure-Python geometry engine.

Usage:
  python main.py Alice --font /path/to/font.ttf
  python main.py --help
"""
import argparse
import random
from pathlib import Path


def _heights_with_min_diff(
    n: int,
    base: float,
    variation: float,
    min_diff: float,
    rng: random.Random,
) -> list[float]:
    """
    Generate n heights in [base, base+variation] where every adjacent pair
    differs by at least min_diff.  Samples uniformly from the valid intervals
    at each step so the distribution isn't skewed toward the extremes.
    """
    heights: list[float] = []
    for _ in range(n):
        prev = heights[-1] if heights else None
        if prev is None:
            h = base + rng.uniform(0, variation)
        else:
            # Two valid sub-ranges: below (prev - min_diff) and above (prev + min_diff)
            intervals: list[tuple[float, float]] = []
            if prev - min_diff >= base:
                intervals.append((base, prev - min_diff))
            if prev + min_diff <= base + variation:
                intervals.append((prev + min_diff, base + variation))

            if intervals:
                total_w = sum(hi - lo for lo, hi in intervals)
                r = rng.uniform(0, total_w)
                cumw = 0.0
                h = intervals[-1][1]  # fallback to upper bound
                for lo, hi in intervals:
                    w = hi - lo
                    if r <= cumw + w:
                        h = lo + (r - cumw)
                        break
                    cumw += w
            else:
                # variation < min_diff — alternate between extremes
                h = (base + variation) if len(heights) % 2 == 0 else base
        heights.append(h)
    return heights


def main():
    parser = argparse.ArgumentParser(
        description="Generate a name keyring preview (SVG) and printable solid (STL)."
    )
    parser.add_argument(
        "name", nargs="?", default=None,
        help="Name to render, e.g. Alice (omit when using --names-file)",
    )
    parser.add_argument(
        "--names-file", metavar="FILE",
        help="Text file with one name per line; processes every name in sequence",
    )
    parser.add_argument("--font", required=True, help="Path to a .ttf font file")
    parser.add_argument("--font-dir", help="Directory of .ttf files")
    parser.add_argument(
        "--cap-height", type=float, default=15.0, metavar="MM",
        help="Capital-letter height in mm (default 15)",
    )
    parser.add_argument(
        "--base-height", type=float, default=4.0, metavar="MM",
        help="Base extrusion height in mm (default 4.0)",
    )
    parser.add_argument(
        "--height-variation", type=float, default=1.5, metavar="MM",
        help="Max random height added per letter (default 1.5)",
    )
    parser.add_argument(
        "--min-height-diff", type=float, default=0.5, metavar="MM",
        help="Min height difference between adjacent letters (default 0.5)",
    )
    parser.add_argument(
        "--y-variation", type=float, default=2.0, metavar="MM",
        help="Max random upward Y shift per letter in mm (default 2.0)",
    )
    parser.add_argument(
        "--min-overlap", type=float, default=1.2, metavar="MM",
        help="Minimum letter overlap in mm (default 1.2)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="RNG seed (default: hash of name)",
    )
    parser.add_argument(
        "--keyring", choices=["left", "right", "none"], default="left",
        help="Keyring star position (default: left)",
    )
    parser.add_argument(
        "--out", default=".", metavar="DIR",
        help="Output directory (default: current directory)",
    )
    parser.add_argument(
        "--list-fonts", action="store_true",
        help="List .ttf files in --font-dir and exit",
    )
    args = parser.parse_args()

    if args.list_fonts:
        d = Path(args.font_dir or ".")
        fonts = sorted(d.glob("**/*.ttf"))
        print(*fonts, sep="\n") if fonts else print(f"No .ttf files in {d}")
        return

    # ── collect names ─────────────────────────────────────────────────────────
    names: list[str] = []
    if args.names_file:
        path = Path(args.names_file)
        lines = path.read_text(encoding="utf-8").splitlines()
        names = [ln.strip() for ln in lines if ln.strip()]
    if args.name:
        names.append(args.name)
    if not names:
        print("Error: provide a name or --names-file", file=__import__("sys").stderr)
        raise SystemExit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load font once for all names ──────────────────────────────────────────
    from keyrings.font_glyphs import load_font, get_scale, extract_glyph
    from keyrings.layout import compute_layout
    from keyrings.preview import render_svg_preview
    from keyrings.solid import build_keyring_solid

    print(f"Loading font: {args.font}")
    font = load_font(args.font)
    scale = get_scale(font, args.cap_height)
    print(f"Scale: {scale:.5f} mm/unit  (cap height → {args.cap_height} mm)")
    print(f"\nProcessing {len(names)} name(s)…\n")

    errors: list[str] = []

    for name in names:
        print(f"{'─'*50}")
        print(f'  Name: "{name}"')

        seed = args.seed if args.seed is not None else abs(hash(name)) % (2**31)
        rng = random.Random(seed)

        # glyphs
        try:
            glyphs = []
            for char in name:
                g = extract_glyph(font, char)
                info = (
                    f"bounds {tuple(round(v*scale,2) for v in g.shape.bounds)} mm"
                    if g.shape else "no ink"
                )
                print(f"    {char!r}: advance={g.advance_width_units * scale:.2f} mm  {info}")
                glyphs.append(g)
        except ValueError as exc:
            print(f"  SKIP — {exc}")
            errors.append(f"{name}: {exc}")
            continue

        # layout
        offsets = compute_layout(glyphs, scale, args.min_overlap)

        # heights
        heights = _heights_with_min_diff(
            len(name), args.base_height, args.height_variation,
            args.min_height_diff, rng,
        )
        print(f"  Heights: {[round(h,2) for h in heights]}")

        # y offsets
        y_offsets = [rng.uniform(0, args.y_variation) for _ in name]
        print(f"  Y-offs:  {[round(y,2) for y in y_offsets]}")

        # SVG
        svg_path = out_dir / f"{name}_preview.svg"
        render_svg_preview(glyphs, offsets, y_offsets, scale, name, str(svg_path))
        print(f"  SVG  → {svg_path}")

        # STL
        try:
            print(f"  Building solid…")
            mesh = build_keyring_solid(
                glyphs, offsets, heights, y_offsets, scale, args.keyring,
            )
            stl_path = out_dir / f"{name}.stl"
            mesh.export(str(stl_path))
            wt = "watertight" if mesh.is_watertight else "NOT watertight ⚠"
            print(f"  STL  → {stl_path}  [{wt}, {len(mesh.faces):,} faces]")
            if not mesh.is_watertight:
                errors.append(f"{name}: mesh not watertight")
        except Exception as exc:
            print(f"  STL FAILED — {exc}")
            errors.append(f"{name}: {exc}")

        print()

    print(f"{'─'*50}")
    print(f"Done. {len(names) - len(errors)}/{len(names)} succeeded.")
    if errors:
        print("Errors:")
        for e in errors:
            print(f"  • {e}")


if __name__ == "__main__":
    main()
