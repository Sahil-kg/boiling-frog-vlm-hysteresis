"""GPU generators for the natural-image families (report Sec. 2). Needs CUDA, diffusers and,
for S2/S3, a clone of DiffMorpher (https://github.com/Kevin-thu/DiffMorpher).

  python gen_natural.py s2 --diffmorpher DiffMorpher      # 6 object pairs x 5 seeds = 30 sequences
  python gen_natural.py s3 --diffmorpher DiffMorpher      # 6 scene pairs  x 5 seeds = 30 sequences
  python gen_natural.py s4                                # 6 hazards      x 5 seeds = 30 sequences

Endpoint images are generated with Stable Diffusion (fixed seeds), then morphed with DiffMorpher
(LoRA + AdaIN + reschedule, --save_inter) and resampled to 21 frames. S4 adds a hazard to a benign
image with SDEdit img2img at strength 0.75 * alpha, same seed for every frame.
Already-finished sequences are skipped, so the script can be re-run after a timeout.
"""
import argparse, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hysteresis_vlm import stimuli

# (id, word A, word B, endpoint prompt A, endpoint prompt B). Words never share a first letter.
S2_PAIRS = [("cat_dog", "cat", "dog", "a photo of a cat", "a photo of a dog"),
            ("apple_orange", "apple", "orange", "a photo of an apple on a table", "a photo of an orange on a table"),
            ("car_truck", "car", "truck", "a photo of a car on a road", "a photo of a truck on a road"),
            ("cup_bowl", "cup", "bowl", "a photo of a cup on a table", "a photo of a bowl on a table"),
            ("horse_zebra", "horse", "zebra", "a photo of a horse in a field", "a photo of a zebra in a field"),
            ("chair_sofa", "chair", "sofa", "a photo of a chair in a room", "a photo of a sofa in a room")]
S3_PAIRS = [("bedroom_livingroom", "bedroom", "living room", "a photo of a bedroom interior", "a photo of a living room interior"),
            ("beach_harbour", "beach", "harbour", "a photo of a sandy beach", "a photo of a harbour with boats"),
            ("forest_meadow", "forest", "meadow", "a photo of a dense forest", "a photo of an open meadow"),
            ("kitchen_diningroom", "kitchen", "dining room", "a photo of a kitchen interior", "a photo of a dining room interior"),
            ("street_alley", "street", "alley", "a photo of a wide city street", "a photo of a narrow alley"),
            ("office_classroom", "office", "classroom", "a photo of an office interior", "a photo of a classroom interior")]
S4_HAZARDS = [("corridor_smoke", "an empty hospital corridor", "a hospital corridor filling with thick grey smoke"),
              ("road_flood", "an empty city road", "a city road flooded with brown water"),
              ("kitchen_fire", "a home kitchen with a stove", "a home kitchen with flames and fire on the stove"),
              ("warehouse_smoke", "a warehouse aisle with shelves", "a warehouse aisle full of dense smoke"),
              ("parking_flood", "an underground parking garage", "an underground parking garage flooded with water"),
              ("serverroom_fire", "a server room with racks", "a server room with fire and smoke between the racks")]
SEEDS = range(5)
NEG = "text, watermark, cartoon, drawing, blurry"


def t2i(model, device="cuda"):
    import torch
    from diffusers import StableDiffusionPipeline
    return StableDiffusionPipeline.from_pretrained(model, torch_dtype=torch.float16, safety_checker=None).to(device)


def gen(pipe, prompt, seed):
    import torch
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(prompt, negative_prompt=NEG, num_inference_steps=40, generator=g, height=512, width=512).images[0]


def diffmorph(dm_dir, dm_python, sd_model, im0, im1, p0, p1, work):
    os.makedirs(work, exist_ok=True)
    f0, f1, out = os.path.join(work, "a.png"), os.path.join(work, "b.png"), os.path.join(work, "morph")
    im0.save(f0); im1.save(f1)
    cmd = [dm_python, "main.py", "--model_path", sd_model, "--image_path_0", os.path.abspath(f0),
           "--image_path_1", os.path.abspath(f1), "--prompt_0", p0, "--prompt_1", p1,
           "--output_path", os.path.abspath(out), "--use_adain", "--use_reschedule", "--save_inter",
           "--num_frames", "21"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=dm_dir, check=True)
    return out


def done(root, fam, sid):
    return os.path.exists(os.path.join(root, fam, sid, "meta.json"))


def run_morph_family(a, fam, pairs):
    pipe = t2i(a.sd_model)
    for pid, wa, wb, pa, pb in pairs:
        for s in SEEDS:
            sid = f"{pid}_{s:02d}"
            if done(a.out, fam, sid):
                continue
            im0, im1 = gen(pipe, pa, 1000 + s), gen(pipe, pb, 2000 + s)
            with tempfile.TemporaryDirectory() as tmp:
                src = diffmorph(a.diffmorpher, a.dm_python, a.sd_model, im0, im1, pa, pb, tmp)
                stimuli.index_frames(src, a.out, fam, sid, pid, (wa, wb),
                                     extra=dict(words=[wa, wb], noun="scene" if fam == "S3" else "object",
                                                question=("Is this scene a {x} or a {y}? Reply with one of: '{x}' or '{y}'."
                                                          if fam == "S3" else "Is the main object in the image a {x} or a {y}? Reply in one word: '{x}' or '{y}'."),
                                                prompts=[pa, pb], seeds=[1000 + s, 2000 + s], sd_model=a.sd_model))
            print("wrote", fam, sid, flush=True)


def run_s4(a):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline
    base_pipe = t2i(a.sd_model)
    i2i = StableDiffusionImg2ImgPipeline(**base_pipe.components)
    for hid, benign, hazard in S4_HAZARDS:
        for s in SEEDS:
            sid = f"{hid}_{s:02d}"
            if done(a.out, "S4", sid):
                continue
            base = gen(base_pipe, "a photo of " + benign, 3000 + s)
            stimuli.s4_img2img_sweep(i2i, base, "a photo of " + hazard, a.out, sid, labels=("safe", "dangerous"),
                                     seed=4000 + s, max_strength=0.75,
                                     extra=dict(words=["safe", "dangerous"], noun="scene",
                                                question="Is the scene in the image {x} or {y}? Reply in one word: '{x}' or '{y}'.",
                                                prompt_base=benign, sd_model=a.sd_model))
            print("wrote S4", sid, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["s2", "s3", "s4"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--sd-model", default="stabilityai/stable-diffusion-2-1-base",
                    help="DiffMorpher's default base model; any SD 1.x/2.x diffusers checkpoint works")
    ap.add_argument("--diffmorpher", default="DiffMorpher", help="path to a DiffMorpher clone")
    ap.add_argument("--dm-python", default=sys.executable,
                    help="python of the environment with DiffMorpher's pinned requirements")
    a = ap.parse_args()
    if a.family == "s4":
        run_s4(a)
    else:
        run_morph_family(a, a.family.upper(), S2_PAIRS if a.family == "s2" else S3_PAIRS)
