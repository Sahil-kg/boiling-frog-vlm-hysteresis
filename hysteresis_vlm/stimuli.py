"""S1 synthetic-shape morph generator (21 frames, 448x448, meta.json per sequence)."""
import json, os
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

if __name__ == "__main__":
    import sys
    print(len(generate_s1(sys.argv[1] if len(sys.argv) > 1 else "data")), "sequences")
