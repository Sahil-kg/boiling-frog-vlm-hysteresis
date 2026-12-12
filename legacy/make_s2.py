import sys, io, json, os; sys.path.insert(0, '.')
import numpy as np, pyarrow.parquet as pq
from PIL import Image
cats, dogs = [], []
def grab(path, want, dest):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200):
        d = batch.to_pydict()
        for im, lb in zip(d["image"], d["label"]):
            if lb == want and len(dest) < 40: dest.append(im["bytes"])
        if len(dest) >= 40: return
grab("raw/afhq/train1.parquet", 0, cats); grab("raw/afhq/train0.parquet", 1, dogs)
print(len(cats), len(dogs))
rng = np.random.default_rng(0); N = 12; ALPHAS = np.linspace(0, 1, 21)
for v in range(N):
    A = Image.open(io.BytesIO(cats[v])).convert("RGB").resize((448, 448)); B = Image.open(io.BytesIO(dogs[v])).convert("RGB").resize((448, 448))
    sid = f"cat_dog_{v:02d}"; d = f"data/S2/{sid}"; os.makedirs(d, exist_ok=True)
    for i, a in enumerate(ALPHAS): Image.blend(A, B, float(a)).save(f"{d}/frame_{i:02d}.png")
    json.dump(dict(id=sid, family="S2", continuum="cat_dog", labels=["cat", "dog"], alphas=[round(float(x), 4) for x in ALPHAS],
                   method="pixel cross-dissolve (DiffMorpher NOT used)", source="AFHQ (huggan/AFHQ), CC BY-NC 4.0", pair=[v, v]), open(f"{d}/meta.json", "w"), indent=1)
print("S2 written")
