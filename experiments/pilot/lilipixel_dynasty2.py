import subprocess, sys, os, json, random

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "diffusers", "transformers>=4.56", "accelerate", "safetensors"], check=True)
import torch
import torch.nn.functional as Fn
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
os.makedirs("/content/out2", exist_ok=True)
model = lp.load_pixel_art_dit("Pinkstack/LiliPixel-V1-190M", device=DEVICE, dtype=torch.bfloat16)
tokenizer, text_encoder = lp.load_text_encoder("MongoDB/voyage-4-nano", device=DEVICE)
print("model loaded", flush=True)

SIZE, STEPS, GUIDANCE = 32, 30, 3.0
SUFFIX = ", transparent background"
POP_CAP = 9
N_GEN = 10
rng = random.Random(11)

WILD_POOL = [
    "jellyfish monster", "cactus monster", "spooky ghost", "one-eyed eyeball monster",
    "robot cat", "skeleton fish", "pumpkin monster", "octopus monster",
    "snail dragon", "moth creature", "bat creature", "frog monster",
]
wild_cache = {}


def encode_one(prompt):
    feats, mask = lp.encode_prompts(tokenizer, text_encoder, [prompt], model.text_len, DEVICE)
    return feats[0].float(), mask[0]


def wild_feats(name):
    if name not in wild_cache:
        wild_cache[name] = encode_one(name + SUFFIX)
    return wild_cache[name]


def blend(fa, ma, fb, mb, alpha):
    both = ma & mb
    out = torch.zeros_like(fa)
    out[both] = (1 - alpha) * fa[both] + alpha * fb[both]
    out[ma & ~mb] = fa[ma & ~mb]
    out[mb & ~ma] = fb[mb & ~ma]
    return out, (ma | mb)


def pooled(f, m):
    w = m.float().unsqueeze(-1)
    v = (f * w).sum(0) / w.sum()
    return Fn.normalize(v, dim=0)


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
individuals = {}
seed_counter = [2000]


def next_seed():
    seed_counter[0] += 1
    return seed_counter[0]

STATE_PATH = "/content/out2/state.pt"

def save_state(current):
    cpu_inds = {}
    for k, v in individuals.items():
        cpu_inds[k] = {"feats": v["feats"].cpu(), "mask": v["mask"].cpu(), "gen": v["gen"],
                       "parents": v["parents"], "alpha": v["alpha"], "mutated": v["mutated"],
                       "wild": v["wild"], "prompt": v["prompt"]}
    torch.save({"individuals": cpu_inds, "pedigree": pedigree, "current": current,
                "seed_counter": seed_counter[0]}, STATE_PATH)

def load_state():
    st = torch.load(STATE_PATH, weights_only=False)
    for k, v in st["individuals"].items():
        v["feats"] = v["feats"].to(DEVICE)
        v["mask"] = v["mask"].to(DEVICE)
        individuals[k] = v
    pedigree.extend(st["pedigree"])
    seed_counter[0] = st["seed_counter"]
    return st["current"]


if os.path.exists(STATE_PATH):
    current = load_state()
    start_gen = max(individuals[c]["gen"] for c in current) + 1
    print(f"resumed from state: {len(individuals)} individuals, next gen {start_gen}", flush=True)
else:
    start_gen = 1
    feats_list, mask_list, seeds = [], [], []
    for fid, prompt in FOUNDERS:
        f, m = encode_one(prompt + SUFFIX)
        individuals[fid] = {"feats": f, "mask": m, "gen": 0, "parents": None,
                            "alpha": None, "mutated": False, "wild": None, "prompt": prompt}
        feats_list.append(f); mask_list.append(m); seeds.append(next_seed())
    imgs = sample_batch(torch.stack(feats_list), torch.stack(mask_list), seeds)
    for (fid, _), im in zip(FOUNDERS, imgs):
        im.save(f"/content/out2/{fid}.png")
        pedigree.append({"id": fid, "gen": 0, "parents": None, "prompt": individuals[fid]["prompt"]})
    print("gen 0 done", flush=True)
    current = [fid for fid, _ in FOUNDERS]
    save_state(current)

for g in range(start_gen, N_GEN + 1):
    # pairing: greedy max-distance (outcrossing)
    vecs = {cid: pooled(individuals[cid]["feats"], individuals[cid]["mask"]) for cid in current}
    pool = current[:]
    pairs = []
    while len(pool) >= 2:
        a = pool.pop(0)
        b = max(pool, key=lambda c: 1 - float(vecs[a] @ vecs[c]))
        pool.remove(b)
        pairs.append((a, b))
    if pool:  # odd one out pairs with a wild partner
        wname = rng.choice(WILD_POOL)
        pairs.append((pool[0], "WILD:" + wname))

    cand = []  # dicts with feats/mask/meta
    for (pa, pb) in pairs:
        A = individuals[pa]
        if pb.startswith("WILD:"):
            wf, wm = wild_feats(pb[5:])
            B = {"feats": wf, "mask": wm}
        else:
            B = individuals[pb]
        pair_children = []
        for ci, a in enumerate((0.35, 0.5, 0.65)):
            f, m = blend(A["feats"], A["mask"], B["feats"], B["mask"], a)
            # third parent: a completely different species mixed into every child
            wname = rng.choice(WILD_POOL)
            wf, wm = wild_feats(wname)
            f, m = blend(f, m, wf, wm, 0.25 + 0.05 * ci)
            pair_children.append({"feats": f, "mask": m, "parents": (pa, pb), "alpha": a,
                                  "mutated": False, "wild": wname})
        # mutation on ~1/3 of children, stronger noise
        for ch in pair_children:
            if rng.random() < 0.34:
                gt = torch.Generator(device=DEVICE).manual_seed(7000 + g * 10 + len(cand))
                ch["feats"] = ch["feats"] + 0.2 * torch.randn(ch["feats"].shape, generator=gt, device=DEVICE) * ch["feats"].std()
                ch["mutated"] = True
        cand += pair_children

    # novelty selection: distance to current population + already-picked siblings
    pop_vecs = [vecs[c] for c in current]
    picked, picked_vecs = [], []
    by_pair = {}
    for i, ch in enumerate(cand):
        by_pair.setdefault(ch["parents"], []).append(i)

    def novelty(i):
        v = pooled(cand[i]["feats"], cand[i]["mask"])
        refs = pop_vecs + picked_vecs
        return min(1 - float(v @ r) for r in refs)

    for pr, idxs in by_pair.items():  # guarantee 1 per pair: its most novel child
        best = max(idxs, key=novelty)
        picked.append(best)
        picked_vecs.append(pooled(cand[best]["feats"], cand[best]["mask"]))
    rest = [i for i in range(len(cand)) if i not in picked]
    rest.sort(key=novelty, reverse=True)
    picked += rest[:max(0, POP_CAP - len(picked))]
    picked.sort()

    feats_list, mask_list, seeds, meta = [], [], [], []
    for k, i in enumerate(picked):
        ch = cand[i]
        cid = f"G{g}-{k+1:02d}"
        individuals[cid] = {"feats": ch["feats"], "mask": ch["mask"], "gen": g,
                            "parents": ch["parents"], "alpha": ch["alpha"],
                            "mutated": ch["mutated"], "wild": ch["wild"], "prompt": None}
        feats_list.append(ch["feats"]); mask_list.append(ch["mask"]); seeds.append(next_seed())
        meta.append(cid)
    imgs = sample_batch(torch.stack(feats_list), torch.stack(mask_list), seeds)
    for cid, im in zip(meta, imgs):
        im.save(f"/content/out2/{cid}.png")
        ind = individuals[cid]
        pedigree.append({"id": cid, "gen": g, "parents": list(ind["parents"]),
                         "alpha": ind["alpha"], "mutated": ind["mutated"], "wild": ind["wild"]})
    current = meta
    save_state(current)
    print(f"gen {g} done", flush=True)

with open("/content/out2/pedigree.json", "w") as fp:
    json.dump(pedigree, fp, indent=1, ensure_ascii=False)

# ---- chart (top margin fixed) ----
gens = {}
for rec in pedigree:
    gens.setdefault(rec["gen"], []).append(rec["id"])
pos = {}
for fid, _ in FOUNDERS:
    pos[fid] = len([k for k in pos if individuals[k]["gen"] == 0])
for g in range(1, N_GEN + 1):
    ids = gens[g]
    def pkey(cid):
        pa, pb = individuals[cid]["parents"]
        return (pos.get(pa, 99), pos.get(pb, 99))
    ids.sort(key=pkey)
    for i, cid in enumerate(ids):
        pos[cid] = i

CELL, LAB = 128, 18
cols = max(len(v) for v in gens.values())
W = cols * CELL
H = (N_GEN + 1) * (CELL + LAB) + LAB
canvas = Image.new("RGB", (W, H), (35, 35, 35))
overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
od = ImageDraw.Draw(overlay)

def cell_xy(cid):
    g = individuals[cid]["gen"]
    return pos[cid] * CELL + CELL // 2, g * (CELL + LAB) + LAB + LAB

for rec in pedigree:
    if rec["parents"]:
        cx, cy = cell_xy(rec["id"])
        for p in rec["parents"]:
            if p in pos:
                px, py = cell_xy(p)
                od.line([px, py + CELL // 2, cx, cy - CELL // 2], fill=(255, 180, 60, 110), width=2)
canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
d = ImageDraw.Draw(canvas)
for rec in pedigree:
    cid = rec["id"]
    cx, cy = cell_xy(cid)
    im = Image.open(f"/content/out2/{cid}.png").convert("RGBA")
    bg = Image.new("RGBA", (32, 32), (70, 70, 70, 255))
    bg.alpha_composite(im)
    canvas.paste(bg.convert("RGB").resize((CELL, CELL), Image.NEAREST), (cx - CELL // 2, cy - CELL // 2))
    tags = []
    if rec.get("mutated"):
        tags.append("MUT")
    if rec.get("wild"):
        tags.append("+" + rec["wild"].split()[0])
    tag = cid + (" " + " ".join(tags) if tags else "")
    d.text((cx - CELL // 2 + 4, cy - CELL // 2 - LAB + 3), tag,
           fill=(255, 255, 120) if tags else (220, 220, 220))
canvas.save("/content/out2/chart_dynasty2.png")
print("chart done", canvas.size, flush=True)
print("DONE", flush=True)
