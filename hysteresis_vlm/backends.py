"""Backends sharing one interface (report Sec. 7.1):

    backend.logits_ab(question, labels, hist, frame) -> (s_A, s_B)

hist  : list of previous turns (image_or_None, answer_or_None), oldest first
frame : current frame (PIL image for VLMs, morph level alpha for the simulator)
backend.grey : the content-free probe frame used by HDD / AnchorGuard
backend.deterministic : True if repeated calls give identical logits (greedy VLMs)

SimulatedBackend (CPU) implements Eq. 5.4; HFChatVLM wraps any Hugging Face chat VLM
(Qwen2.5-VL, InternVL3-hf, LLaVA-OneVision-hf) and reads the first-token logits of the two
label words at the answer position.
"""
import gc
import numpy as np


class SimulatedBackend:
    """Simulated observer with known memory (Eq. 5.4):
        z_t = beta (alpha_t - b) + eps_t + kv * h^v_{t-1} + kt * h^t_{t-1},  eps ~ N(0, sigma^2)
    h^v = sign(alpha_{t-1} - 0.5) if the previous image is in context, h^t = +1/-1 for the
    previous answer B/A if it is in context. The grey probe (frame None) is noiseless with
    base 0, so the grey-probe contrast recovers the history term exactly."""

    deterministic = False
    grey = None

    def __init__(self, kv=0.3, kt=1.0, sigma=0.5, b=0.5, beta=14.0, seed=0):
        self.kv, self.kt, self.sigma, self.b, self.beta = kv, kt, sigma, b, beta
        self.rng = np.random.default_rng(seed)
        self.name = f"sim(kv={kv},kt={kt},sigma={sigma})"

    @staticmethod
    def draw_observer(rng, b_sd=0.06, beta_rng=(10, 18)):
        return float(rng.normal(0.5, b_sd)), float(rng.uniform(*beta_rng))

    def logits_ab(self, question, labels, hist, frame):
        base = 0.0 if frame is None else self.beta * (float(frame) - self.b) + self.rng.normal(0, self.sigma)
        h = 0.0
        if hist:
            im, ans = hist[-1]
            if im is not None:
                h += self.kv * np.sign(float(im) - 0.5)
            if ans is not None:
                h += self.kt * (1.0 if ans == labels[1] else -1.0)
        return 0.0, base + h


class HFChatVLM:
    """Any Hugging Face image-text-to-text chat model. Each previous turn is a user message
    (image and/or question) optionally followed by the assistant's answer; the current frame
    is the last user message. Greedy readout: logits of the first token of each label word."""

    deterministic = True

    def __init__(self, model_id, px=448, dtype="auto", device=None):
        import torch
        from PIL import Image
        from transformers import AutoProcessor
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dtype == "auto":
            if device == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float16 if device == "mps" else torch.float32
        elif isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.proc = AutoProcessor.from_pretrained(model_id)
        import transformers
        new_api = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
        kw = {"dtype" if new_api else "torch_dtype": dtype}
        if device == "cuda":
            kw["device_map"] = "auto"            # spreads 7-8B models over several GPUs if needed
        self.model = self._load(model_id, kw)
        if device != "cuda":
            self.model = self.model.to(device)
        self.model.eval()
        self.device, self.px, self.model_id, self.dtype = device, px, model_id, str(dtype)
        self.name = model_id
        self.grey = Image.new("RGB", (px, px), (128, 128, 128))
        self._ids = {}
        self.n_tokens_last = 0

    @staticmethod
    def _load(model_id, kw):
        import transformers as T
        errs = []
        for cls in ("AutoModelForImageTextToText", "Qwen2_5_VLForConditionalGeneration",
                    "LlavaOnevisionForConditionalGeneration", "AutoModelForVision2Seq"):
            if not hasattr(T, cls):
                continue
            try:
                return getattr(T, cls).from_pretrained(model_id, **kw)
            except Exception as e:              # wrong class for this checkpoint: try the next one
                errs.append(f"{cls}: {e}")
        raise RuntimeError("could not load " + model_id + "\n" + "\n".join(errs))

    def _img(self, im):
        return im.convert("RGB").resize((self.px, self.px))

    def label_ids(self, labels):
        key = tuple(labels)
        if key not in self._ids:
            tok = self.proc.tokenizer
            ids = [tok.encode(l, add_special_tokens=False)[0] for l in labels]
            if ids[0] == ids[1]:
                raise ValueError(f"labels {labels} share their first token; choose other words")
            self._ids[key] = ids
        return self._ids[key]

    def _proc_kwargs(self):
        # Keep one tile per frame for tiling models (InternVL / LLaVA-OV anyres) so a 21-frame
        # history stays within a few thousand image tokens.
        name = type(self.proc).__name__.lower()
        if "internvl" in name:
            return dict(images_kwargs=dict(crop_to_patches=False))
        return {}

    def logits_ab(self, question, labels, hist, frame):
        torch = self.torch
        msgs, imgs = [], []
        for im, ans in hist:
            c = []
            if im is not None:
                c.append({"type": "image"}); imgs.append(self._img(im))
            c.append({"type": "text", "text": question})
            msgs.append({"role": "user", "content": c})
            if ans is not None:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]})
        imgs.append(self._img(frame))
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        try:
            inp = self.proc(text=[text], images=imgs, return_tensors="pt", **self._proc_kwargs())
        except TypeError:
            inp = self.proc(text=[text], images=imgs, return_tensors="pt")
        dev = self.model.device if self.device == "cuda" else self.device
        inp = inp.to(dev)
        for k, v in inp.items():                 # pixel values must match the model dtype
            if torch.is_floating_point(v):
                inp[k] = v.to(self.model.dtype)
        self.n_tokens_last = int(inp["input_ids"].shape[1])
        with torch.no_grad():
            try:
                out = self.model(**inp, logits_to_keep=1)
            except TypeError:
                out = self.model(**inp)
        lg = out.logits[0, -1].float().cpu()
        del out, inp
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        if not torch.isfinite(lg).all():
            raise FloatingPointError("non-finite logits; try --dtype bfloat16 or float32")
        i, j = self.label_ids(labels)
        return float(lg[i]), float(lg[j])


def make_backend(kind, model=None, px=448, dtype="auto", **sim_kw):
    if kind == "sim":
        return SimulatedBackend(**sim_kw)
    if kind in ("hf", "qwen", "internvl", "llava"):
        return HFChatVLM(model, px=px, dtype=dtype)
    raise ValueError(kind)


# Backwards-compatible name used in the report (Table 7.1)
QwenVLBackend = HFChatVLM
