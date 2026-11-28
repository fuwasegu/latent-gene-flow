import subprocess, sys, os, json, random

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "diffusers", "transformers>=4.56", "accelerate", "safetensors"], check=True)
import torch
import numpy as np
from PIL import Image, ImageDraw

subprocess.run(["curl", "-sL", "-o", "/content/pipeline.py",
                "https://huggingface.co/Pinkstack/LiliPixel-V1-190M/raw/main/pipeline.py"], check=True)
import importlib.util
spec = importlib.util.spec_from_file_location("lilipixel_pipeline", "/content/pipeline.py")
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

DEVICE = "cuda"
print("GPU:", torch.cuda.get_device_name(0), flush=True)
os.makedirs("/content/out", exist_ok=True)
model = lp.load_pixel_art_dit("Pinkstack/LiliPixel-V1-190M", device=DEVICE, dtype=torch.bfloat16)
tokenizer, text_encoder = lp.load_text_encoder("MongoDB/voyage-4-nano", device=DEVICE)
print("model loaded", flush=True)

SIZE, STEPS, GUIDANCE = 32, 30, 3.0
SUFFIX = ", transparent background"
POP_CAP = 9
N_GEN = 10
rng = random.Random(7)


def encode_one(prompt):
    feats, mask = lp.encode_prompts(tokenizer, text_encoder, [prompt], model.text_len, DEVICE)
    return feats[0].float(), mask[0]


def blend(fa, ma, fb, mb, alpha):
    both = ma & mb
    out = torch.zeros_like(fa)
    out[both] = (1 - alpha) * fa[both] + alpha * fb[both]
    out[ma & ~mb] = fa[ma & ~mb]
    out[mb & ~ma] = fb[mb & ~ma]
    return out, (ma | mb)


@torch.no_grad()
def sample_batch(feats, mask, seeds):
    dev = torch.device(DEVICE)
    B = feats.shape[0]
    xs = []
    for i in range(B):
        gen = torch.Generator(device=dev).manual_seed(int(seeds[i]))
        xs.append(torch.randn(1, model.in_channels, SIZE, SIZE, device=dev, generator=gen))
    x = torch.cat(xs)
    ts = torch.linspace(1.0, 0.0, STEPS + 1, device=dev)
    feats2 = torch.cat([feats, feats])
    mask2 = torch.cat([mask, mask])
    drop2 = torch.cat([torch.zeros(B, dtype=torch.bool, device=dev),
                       torch.ones(B, dtype=torch.bool, device=dev)])
    for i in range(STEPS):
        xi = torch.cat([x, x])
        t = ts[i].expand(2 * B)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v = model(xi, t, feats2, mask2, drop2)
        v = v.float()
        vc, vu = v.chunk(2)
        v = vu + GUIDANCE * (vc - vu)
        x = x + (ts[i + 1] - ts[i]) * v
    return lp.decode_latents(x)


FOUNDERS = [
    ("F1", "cute green dragon"),
    ("F2", "blue slime monster"),
    ("F3", "red fox"),
    ("F4", "white owl"),
    ("F5", "purple mushroom monster"),
    ("F6", "yellow chick bird"),
]

pedigree = []
individuals = {}  # id -> dict(feats, mask, gen, parents, alpha, mutated, prompt)
seed_counter = [1000]


def next_seed():
    seed_counter[0] += 1
    return seed_counter[0]


# generation 0: founders
feats_list, mask_list, seeds = [], [], []
for fid, prompt in FOUNDERS:
    f, m = encode_one(prompt + SUFFIX)
    individuals[fid] = {"feats": f, "mask": m, "gen": 0, "parents": None,
                        "alpha": None, "mutated": False, "prompt": prompt}
    feats_list.append(f); mask_list.append(m); seeds.append(next_seed())
imgs = sample_batch(torch.stack(feats_list), torch.stack(mask_list), seeds)
for (fid, _), im in zip(FOUNDERS, imgs):
    im.save(f"/content/out/{fid}.png")
    pedigree.append({"id": fid, "gen": 0, "parents": None, "prompt": individuals[fid]["prompt"]})
print("gen 0 done", flush=True)

current = [fid for fid, _ in FOUNDERS]
for g in range(1, N_GEN + 1):
    pool = current[:]
    rng.shuffle(pool)
    pairs = [(pool[i], pool[i + 1]) for i in range(0, len(pool) - 1, 2)]
    children = []  # (parents, alpha, mutated)
    for (pa, pb) in pairs:
        for a in (0.35, 0.5, 0.65):
            children.append(((pa, pb), a, False))
    # one mutation per generation
    mi = rng.randrange(len(children))
    (mp, ma_, _) = children[mi]
    children[mi] = (mp, ma_, True)
    # selection: guarantee 2 per pair, fill to POP_CAP
    keep = []
    by_pair = {}
    for idx, (pr, a, mu) in enumerate(children):
        by_pair.setdefault(pr, []).append(idx)
    for pr, idxs in by_pair.items():
        keep += idxs[:2]
    rest = [i for i in range(len(children)) if i not in keep]
    rng.shuffle(rest)
    keep += rest[:max(0, POP_CAP - len(keep))]
    keep.sort()
    children = [children[i] for i in keep]

    feats_list, mask_list, seeds, meta = [], [], [], []
    for k, ((pa, pb), a, mu) in enumerate(children):
        cid = f"G{g}-{k+1:02d}"
        A, B = individuals[pa], individuals[pb]
        f, m = blend(A["feats"], A["mask"], B["feats"], B["mask"], a)
        if mu:
            gen_t = torch.Generator(device=DEVICE).manual_seed(5000 + g)
            f = f + 0.15 * torch.randn(f.shape, generator=gen_t, device=DEVICE) * f.std()
        individuals[cid] = {"feats": f, "mask": m, "gen": g, "parents": (pa, pb),
                            "alpha": a, "mutated": mu, "prompt": None}
        feats_list.append(f); mask_list.append(m); seeds.append(next_seed())
        meta.append(cid)
    imgs = sample_batch(torch.stack(feats_list), torch.stack(mask_list), seeds)
    for cid, im in zip(meta, imgs):
        im.save(f"/content/out/{cid}.png")
        ind = individuals[cid]
        pedigree.append({"id": cid, "gen": g, "parents": list(ind["parents"]),
                         "alpha": ind["alpha"], "mutated": ind["mutated"]})
    current = meta
    print(f"gen {g} done: {len(current)} children", flush=True)

with open("/content/out/pedigree.json", "w") as fp:
    json.dump(pedigree, fp, indent=1, ensure_ascii=False)

# ---- family tree chart ----
gens = {}
for rec in pedigree:
    gens.setdefault(rec["gen"], []).append(rec["id"])
# order each generation by first parent's x to reduce line crossing
pos = {}
for fid, _ in FOUNDERS:
    pos[fid] = len([k for k in pos if individuals[k]["gen"] == 0])
for g in range(1, N_GEN + 1):
    ids = gens[g]
    ids.sort(key=lambda cid: (pos[individuals[cid]["parents"][0]], pos[individuals[cid]["parents"][1]]))
    for i, cid in enumerate(ids):
        pos[cid] = i

CELL, LAB = 128, 18
cols = max(len(v) for v in gens.values())
W = cols * CELL
H = (N_GEN + 1) * (CELL + LAB)
canvas = Image.new("RGB", (W, H), (35, 35, 35))
overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
od = ImageDraw.Draw(overlay)

def cell_xy(cid):
    g = individuals[cid]["gen"]
    return pos[cid] * CELL + CELL // 2, g * (CELL + LAB) + LAB

for rec in pedigree:
    if rec["parents"]:
        cx, cy = cell_xy(rec["id"])
        for p in rec["parents"]:
            px, py = cell_xy(p)
            od.line([px, py + CELL // 2, cx, cy - CELL // 2], fill=(255, 180, 60, 110), width=2)
canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
d = ImageDraw.Draw(canvas)
for rec in pedigree:
    cid = rec["id"]
    cx, cy = cell_xy(cid)
    im = Image.open(f"/content/out/{cid}.png").convert("RGBA")
    bg = Image.new("RGBA", (32, 32), (70, 70, 70, 255))
    bg.alpha_composite(im)
    canvas.paste(bg.convert("RGB").resize((CELL, CELL), Image.NEAREST), (cx - CELL // 2, cy - CELL // 2))
    tag = cid + (" *MUT*" if rec.get("mutated") else "")
    d.text((cx - CELL // 2 + 4, cy - CELL // 2 - LAB + 3), tag, fill=(255, 255, 120) if rec.get("mutated") else (220, 220, 220))
canvas.save("/content/out/chart_dynasty.png")
print("chart done", canvas.size, flush=True)
print("DONE", flush=True)
