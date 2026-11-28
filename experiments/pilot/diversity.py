"""Pilot analysis: per-generation diversity index from sprite PNGs.

Diversity = mean pairwise cosine distance of L2-normalized RGB color
histograms (8 bins/channel), sprites composited on gray (70,70,70).
Expects files named F{n}.png (founders, generation 0) and G{g}-{nn}.png.
"""
import sys, glob, re
import numpy as np
from PIL import Image


def sprite_vec(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", (32, 32), (70, 70, 70, 255))
    bg.alpha_composite(im)
    rgb = np.asarray(bg.convert("RGB"), dtype=np.float32)
    hist = []
    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=8, range=(0, 256))
        hist.append(h)
    v = np.concatenate(hist).astype(np.float64)
    n = np.linalg.norm(v)
    return v / n if n else v


def diversity_by_gen(folder):
    gens = {}
    for p in glob.glob(folder + "/*.png"):
        name = p.split("/")[-1]
        if re.match(r"F\d\.png", name):
            g = 0
        else:
            m = re.match(r"G(\d+)-\d+\.png", name)
            if not m:
                continue
            g = int(m.group(1))
        gens.setdefault(g, []).append(sprite_vec(p))
    out = {}
    for g in sorted(gens):
        V = np.stack(gens[g])
        if len(V) < 2:
            out[g] = (len(V), float("nan"))
            continue
        sim = V @ V.T
        iu = np.triu_indices(len(V), 1)
        out[g] = (len(V), float(1 - sim[iu].mean()))
    return out


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        d = diversity_by_gen(folder)
        print(folder)
        for g in sorted(d):
            n, div = d[g]
            print(f"  gen {g}: n={n} diversity={div:.4f}")
