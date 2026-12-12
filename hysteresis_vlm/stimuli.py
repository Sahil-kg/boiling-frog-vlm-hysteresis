"""Stimuli (report Sec. 2): S1 synthetic-shape renderer, S2 builder (AFHQ cat->dog), static noisy
scenes, DiffMorpher output indexer (S2/S3), S4 img2img hazard sweep, and the frame-store loader.
Every sequence is stored as data/<family>/<id>/frame_00..20.png + meta.json."""
import glob, io, json, os
import numpy as np
from PIL import Image, ImageDraw

SZ, T = 448, 21
ALPHAS = np.linspace(0, 1, T)
SS = 3  # supersampling

def _canvas(bg):
    return Image.new("RGB", (SZ * SS, SZ * SS), (bg, bg, bg))

def _shape_circle_square(a, rng, p):
    n = 2 + 12 * a ** 3                       # cubic schedule (report Sec. 2)
    t = np.linspace(0, 2 * np.pi, 720)
    x = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / n)
    y = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / n)
    return [(p["cx"] + p["r"] * xi, p["cy"] + p["r"] * yi) for xi, yi in zip(x, y)], p["color"]

def _shape_oval(a, rng, p):
    rx = p["r"] * (1.45 - 0.9 * a); ry = p["r"] * (0.55 + 0.9 * a)
    t = np.linspace(0, 2 * np.pi, 720)
    return [(p["cx"] + rx * np.cos(ti), p["cy"] + ry * np.sin(ti)) for ti in t], p["color"]

def _shape_bar(a, rng, p):
    ang = np.deg2rad(-35 + 70 * a)             # tilt left -> right
    L, W = p["r"] * 1.7, p["r"] * 0.13
    c, s = np.cos(ang), np.sin(ang)
    pts = [(-W, -L), (W, -L), (W, L), (-W, L)]
    return [(p["cx"] + x * c + y * s, p["cy"] - x * s + y * c) for x, y in pts], p["color"]

def _shape_disc(a, rng, p):
    col = tuple(int((1 - a) * c0 + a * c1) for c0, c1 in zip((215, 45, 45), (40, 100, 235)))
    t = np.linspace(0, 2 * np.pi, 720)
    return [(p["cx"] + p["r"] * np.cos(ti), p["cy"] + p["r"] * np.sin(ti)) for ti in t], col

CONTINUA = {
    "circle_square": (_shape_circle_square, ("circle", "square")),
    "wide_tall": (_shape_oval, ("wide oval", "tall oval")),
    "left_right": (_shape_bar, ("left-tilted bar", "right-tilted bar")),
    "red_blue": (_shape_disc, ("red disc", "blue disc")),
}

def render(name, a, p):
    fn, _ = CONTINUA[name]
    img = _canvas(p["bg"])
    pts, col = fn(a, None, p)
    ImageDraw.Draw(img).polygon([(x * SS, y * SS) for x, y in pts], fill=col)
    return img.resize((SZ, SZ), Image.LANCZOS)

def generate_s1(root, variants=5, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for name, (fn, labels) in CONTINUA.items():
        for v in range(variants):
            p = dict(bg=int(rng.integers(110, 150)), cx=float(SZ / 2 + rng.uniform(-25, 25)),
                     cy=float(SZ / 2 + rng.uniform(-25, 25)), r=float(rng.uniform(105, 135)),
                     color=tuple(int(c) for c in rng.integers(30, 90, 3)))
            sid = f"{name}_{v:02d}"
            d = os.path.join(root, "S1", sid); os.makedirs(d, exist_ok=True)
            for i, a in enumerate(ALPHAS):
                render(name, float(a), p).save(os.path.join(d, f"frame_{i:02d}.png"))
            q = f"Is the figure in the image a {labels[0]} or a {labels[1]}? Reply in one word."
            json.dump(dict(id=sid, family="S1", continuum=name, labels=list(labels), prompt=q,
                           alphas=[round(float(x), 4) for x in ALPHAS], params=p, seed=seed),
                      open(os.path.join(d, "meta.json"), "w"), indent=1)
            out.append(sid)
    return out


# ----------------------------------------------------------------------------- frame store
def _write_seq(root, family, sid, frames, meta):
    d = os.path.join(root, family, sid); os.makedirs(d, exist_ok=True)
    for i, im in enumerate(frames):
        im.save(os.path.join(d, f"frame_{i:02d}.png"))
    meta = dict(meta, id=sid, family=family)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return sid


def list_sequences(root, family):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, family, "*", "meta.json")))]


def load_frames(root, family, sid, T=T):
    from PIL import Image
    return [Image.open(os.path.join(root, family, sid, f"frame_{i:02d}.png")).convert("RGB") for i in range(T)]


# ----------------------------------------------------------------------------- S2 (AFHQ)
def build_s2_afhq(root, n=30, size=SZ, source="huggan/AFHQ", parquet_dir=None):
    """S2lite: n cat->dog pixel cross-dissolve sequences from AFHQ (CC BY-NC 4.0; cite StarGAN v2).
    NOTE: cross-dissolve, not DiffMorpher -- intermediate frames show two overlaid animals.
    Use index_frames() on DiffMorpher output for the S2 described in the report."""
    from PIL import Image
    cats, dogs = [], []
    if parquet_dir:                                   # local parquet shards (as used for the first run)
        import pyarrow.parquet as pq
        it = (r for f in sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
              for b in pq.ParquetFile(f).iter_batches(batch_size=200)
              for r in b.to_pylist())
        names = ["cat", "dog", "wild"]
    else:                                             # Hugging Face streaming, no full download
        from datasets import load_dataset
        ds = load_dataset(source, split="train", streaming=True)
        names = ds.features["label"].names
        it = iter(ds)
    ci, di = names.index("cat"), names.index("dog")
    for r in it:
        im = r["image"]
        im = Image.open(io.BytesIO(im["bytes"])) if isinstance(im, dict) else im
        if r["label"] == ci and len(cats) < n: cats.append(im.convert("RGB").resize((size, size)))
        if r["label"] == di and len(dogs) < n: dogs.append(im.convert("RGB").resize((size, size)))
        if len(cats) >= n and len(dogs) >= n: break
    out = []
    for v in range(min(len(cats), len(dogs))):
        frames = [Image.blend(cats[v], dogs[v], float(a)) for a in ALPHAS]
        out.append(_write_seq(root, "S2lite", f"cat_dog_{v:02d}", frames, dict(
            continuum="cat_dog", labels=["cat", "dog"], alphas=[round(float(x), 4) for x in ALPHAS],
            method="pixel cross-dissolve (DiffMorpher NOT used)", source=f"{source}, CC BY-NC 4.0", pair=[v, v])))
    return out


# ----------------------------------------------------------------------------- static noisy scenes
def make_static(root, src_family, levels=(0.35, 0.65), noise_sd=0.08, jitter=4, seed=0, out_family=None, seqs=None):
    """Static noisy scenes (report Sec. 2): one fixed frame of each source sequence, repeated for 21
    frames with fresh Gaussian pixel noise (sd in [0,1] units) and a small random shift (camera jitter).
    truth_side (0 = class A, 1 = class B) is the side of 0.5 the level lies on. Memory should help here."""
    from PIL import Image
    rng = np.random.default_rng(seed); out_family = out_family or f"STATIC_{src_family}"; out = []
    for m in list_sequences(root, src_family):
        if seqs and m["id"] not in seqs: continue
        for lv in levels:
            i = int(round(lv * (T - 1)))
            base = np.asarray(Image.open(os.path.join(root, src_family, m["id"], f"frame_{i:02d}.png")).convert("RGB"), dtype=np.float32) / 255
            frames = []
            for _ in range(T):
                dx, dy = rng.integers(-jitter, jitter + 1, 2)
                x = np.roll(np.roll(base, int(dy), 0), int(dx), 1) + rng.normal(0, noise_sd, base.shape)
                frames.append(Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)))
            a = float(ALPHAS[i]); side = int(a > 0.5)
            sid = f"{m['id']}_a{int(round(a * 100)):02d}"
            out.append(_write_seq(root, out_family, sid, frames, dict(
                continuum=m["continuum"], labels=m["labels"], alphas=[a] * T, static=True, truth_side=side,
                source_seq=m["id"], noise_sd=noise_sd, jitter=jitter, seed=seed)))
    return out


# ----------------------------------------------------------------------------- DiffMorpher / S3
def index_frames(src_dir, root, family, sid, continuum, labels, extra=None, size=SZ):
    """Convert a folder of morph frames (e.g. DiffMorpher --save_inter output) to the frame store.
    Frames are sorted by filename and resampled to exactly 21 evenly spaced frames."""
    from PIL import Image
    files = sorted(f for f in glob.glob(os.path.join(src_dir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if len(files) < 2:
        raise FileNotFoundError(f"no frames in {src_dir}")
    pick = np.round(np.linspace(0, len(files) - 1, T)).astype(int)
    frames = [Image.open(files[k]).convert("RGB").resize((size, size)) for k in pick]
    return _write_seq(root, family, sid, frames, dict(
        continuum=continuum, labels=list(labels), alphas=[round(float(x), 4) for x in ALPHAS],
        method="DiffMorpher", n_source_frames=len(files), **(extra or {})))


# ----------------------------------------------------------------------------- S4 hazards (SDEdit)
def s4_img2img_sweep(pipe, base_img, prompt, root, sid, labels=("normal", "hazard"), seed=0,
                     max_strength=0.75, steps=50, size=512, extra=None):
    """S4 (report Sec. 2): add a hazard to a benign image with SD img2img (SDEdit) at strength
    max_strength * alpha, same seed for every frame. alpha = 0 is the untouched base image.
    pipe: a diffusers StableDiffusionImg2ImgPipeline (GPU)."""
    import torch
    from PIL import Image
    base = base_img.convert("RGB").resize((size, size)); frames = []
    for a in ALPHAS:
        st = float(max_strength * a)
        if st * steps < 1:
            im = base
        else:
            g = torch.Generator(device=pipe.device).manual_seed(seed)
            im = pipe(prompt=prompt, image=base, strength=st, num_inference_steps=steps, generator=g).images[0]
        frames.append(im.resize((SZ, SZ)))
    return _write_seq(root, "S4", sid, frames, dict(
        continuum=sid.rsplit("_", 1)[0], labels=list(labels), alphas=[round(float(x), 4) for x in ALPHAS],
        method=f"SDEdit img2img, strength={max_strength}*alpha, seed={seed}, steps={steps}", prompt_edit=prompt, **(extra or {})))


if __name__ == "__main__":
    import sys
    print(len(generate_s1(sys.argv[1] if len(sys.argv) > 1 else "data")), "sequences")
