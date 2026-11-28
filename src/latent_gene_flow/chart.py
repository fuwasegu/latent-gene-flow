"""Family tree chart rendering from pedigree JSON and generated sprites."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def render_family_chart(
    pedigree: list[dict[str, Any]],
    sprites_dir: str | Path,
    out_path: str | Path,
    cell: int = 96,
    label_height: int = 18,
) -> Path:
    """Render a multi-generation family tree chart with parent-child edges."""
    sprites_dir = Path(sprites_dir)
    out_path = Path(out_path)

    by_id: dict[str, dict[str, Any]] = {rec["id"]: rec for rec in pedigree}
    gens: dict[int, list[str]] = {}
    for rec in pedigree:
        gens.setdefault(int(rec["gen"]), []).append(rec["id"])

    max_gen = max(gens) if gens else 0
    pos: dict[str, int] = {}
    for i, fid in enumerate(gens.get(0, [])):
        pos[fid] = i

    for g in range(1, max_gen + 1):
        ids = list(gens.get(g, []))

        def pkey(cid: str) -> tuple[int, int]:
            parents = by_id[cid].get("parents") or []
            p0 = pos.get(parents[0], 999) if len(parents) >= 1 else 999
            p1 = pos.get(parents[1], p0) if len(parents) >= 2 else p0
            return (p0, p1)

        ids.sort(key=pkey)
        for i, cid in enumerate(ids):
            pos[cid] = i

    cols = max((len(v) for v in gens.values()), default=1)
    W = cols * cell
    H = (max_gen + 1) * (cell + label_height) + label_height
    canvas = Image.new("RGB", (W, H), (35, 35, 35))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    def cell_xy(cid: str) -> tuple[int, int]:
        g = int(by_id[cid]["gen"])
        return pos[cid] * cell + cell // 2, g * (cell + label_height) + label_height + cell // 2

    for rec in pedigree:
        parents = rec.get("parents") or []
        if parents:
            cx, cy = cell_xy(rec["id"])
            for p in parents:
                if p in pos:
                    px, py = cell_xy(p)
                    od.line(
                        [px, py + cell // 2, cx, cy - cell // 2],
                        fill=(255, 180, 60, 110),
                        width=2,
                    )

    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    for rec in pedigree:
        cid = rec["id"]
        sprite_path = sprites_dir / f"{cid}.png"
        if not sprite_path.exists():
            continue
        cx, cy = cell_xy(cid)
        im = Image.open(sprite_path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (70, 70, 70, 255))
        bg.alpha_composite(im)
        canvas.paste(
            bg.convert("RGB").resize((cell, cell), Image.NEAREST),
            (cx - cell // 2, cy - cell // 2),
        )
        tags: list[str] = []
        if rec.get("mutated"):
            tags.append("M")
        if rec.get("wild"):
            tags.append("+" + str(rec["wild"]).split()[0][:6])
        tag = cid + (" " + " ".join(tags) if tags else "")
        draw.text(
            (cx - cell // 2 + 3, cy - cell // 2 - label_height + 2),
            tag,
            fill=(255, 255, 120) if tags else (220, 220, 220),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
