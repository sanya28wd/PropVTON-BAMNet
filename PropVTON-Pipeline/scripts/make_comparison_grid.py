#!/usr/bin/env python3
"""Build a qualitative comparison grid per pair for A/B/C inspection.

Columns: original person | garment | AutoMasker M0 | BAM-Net M* | A output | B output | C output.
Missing cells are filled with a labeled placeholder (never silently dropped).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

COLS = ["person", "garment", "automasker_M0", "bamnet_M", "A", "B", "C"]


def _placeholder(label: str, size=(256, 256)) -> Image.Image:
    img = Image.new("RGB", size, (235, 235, 235)); d = ImageDraw.Draw(img)
    d.text((8, 8), label + "\n(n/a)", fill=(120, 120, 120)); return img


def _fit(img: Image.Image, size=(256, 256)) -> Image.Image:
    img = img.convert("RGB"); img.thumbnail(size, Image.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255)); canvas.paste(img, ((size[0] - img.size[0]) // 2, (size[1] - img.size[1]) // 2))
    return canvas


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts-root", required=True, help="dir with artifacts/ + A/ B/ C/ outputs")
    p.add_argument("--output", required=True)
    p.add_argument("--cell", type=int, default=256)
    args = p.parse_args(argv)
    root = Path(args.artifacts_root); cell = args.cell

    # discover pair keys from artifacts
    art = root / "artifacts"
    keys = set()
    for exp in ("A", "B", "C"):
        d = art / exp
        if d.is_dir():
            for f in d.glob("*__*__person.png"):
                keys.add(f.name.rsplit("__person", 1)[0])
    keys = sorted(keys)
    if not keys:
        print("no pairs found"); return 1

    rows = []
    for key in keys:
        cells = []
        person_id, garment_id = key.split("__", 1)
        def find(suffix, exp):
            for e in ([exp] + [x for x in ("A", "B", "C") if x != exp]):
                p = art / e / f"{key}{suffix}"
                if p.is_file(): return p
            return None
        person = find("__person.png", "A"); garment = find("__garment.png", "A")
        m0 = find("__automasker_M0.png", "A"); mstar = find("__bamnet_M.png", "B")
        cells.append(_fit(Image.open(person)) if person else _placeholder("person", (cell, cell)))
        cells.append(_fit(Image.open(garment)) if garment else _placeholder("garment", (cell, cell)))
        cells.append(_fit(Image.open(m0).convert("L")) if m0 else _placeholder("automasker_M0", (cell, cell)))
        cells.append(_fit(Image.open(mstar).convert("L")) if mstar else _placeholder("bamnet_M", (cell, cell)))
        for exp in ("A", "B", "C"):
            out = root / exp / f"{key}.png"
            cells.append(_fit(Image.open(out)) if out.is_file() else _placeholder(exp, (cell, cell)))
        rows.append(cells)

    header = [_placeholder(c, (cell, cell)) for c in COLS]
    grid = Image.new("RGB", (cell * len(COLS), cell * (len(rows) + 1)), (255, 255, 255))
    for j, h in enumerate(header):
        grid.paste(h, (j * cell, 0))
    for i, row in enumerate(rows):
        for j, cell_img in enumerate(row):
            grid.paste(cell_img, (j * cell, (i + 1) * cell))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    print(f"wrote {args.output} ({len(rows)} pairs x {len(COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
