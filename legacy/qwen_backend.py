"""Real VLM backend (Qwen2.5-VL, HF Transformers) + CLIP drift embedder + AnchorGuard/HDD on label-logit difference."""
import torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

class QwenVL:
    def __init__(self, path, dev="mps", px=224, dtype=torch.float16):
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=dtype).to(dev).eval()
        self.dev, self.px = dev, px
        self.grey = Image.new("RGB", (px, px), (128, 128, 128))

    def _img(self, im):
        return im.convert("RGB").resize((self.px, self.px))

    @torch.no_grad()
    def label_logits(self, question, labels, hist, frame):
        """hist: list of (image_or_None, answer_or_None) previous turns; frame: current PIL image.
        Returns (sA, sB): logits of the first token of each label word at the next position."""
        msgs, imgs = [], []
        for im, ans in hist:
            c = []
            if im is not None: c.append({"type": "image"}); imgs.append(self._img(im))
            c.append({"type": "text", "text": question})
            msgs.append({"role": "user", "content": c})
            if ans is not None: msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}); imgs.append(self._img(frame))
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=imgs, return_tensors="pt").to(self.dev)
        out = self.model(**inp, logits_to_keep=1)
        lg = out.logits[0, -1].float().cpu()
        del out, inp
        import gc; gc.collect(); torch.mps.empty_cache()
        ids = [self.proc.tokenizer.encode(l)[0] for l in labels]
        return float(lg[ids[0]]), float(lg[ids[1]])

class ClipEmb:
    def __init__(self, dev="cpu"):
        from transformers import CLIPModel, CLIPProcessor
        self.m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval(); self.p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    @torch.no_grad()
    def __call__(self, im):
        e = self.m.get_image_features(**self.p(images=im.convert("RGB"), return_tensors="pt"))
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        e = e[0].float(); return (e / e.norm()).numpy()

def run_sequence(vm, frames, question, labels, order, mode, mitig=None, clip=None, tau=0.10, s=0.03, lam_max=1.0):
    """frames in presentation order. labels=(A,B) as *words*; order = which word is 'class A'.
    mode: 'iso' | 'full' (images+answers) | 'img' (images only) | 'txt' (answers only) | 'flip'.
    Returns P(B) per presented frame, answers."""
    A, B = labels; hist, P, answers = [], [], []
    anc = None; last = None
    for t, fr in enumerate(frames):
        h = [] if mode == "iso" else list(hist)
        sA, sB = vm.label_logits(question, (A, B), h, fr); z = sB - sA
        if mitig and t > 0 and mode != "iso":
            e = clip(fr); anc = e if anc is None else anc
            g = 1 / (1 + np.exp(-((1 - float(e @ anc)) - tau) / s)); lam = lam_max * g if mitig == "anchor" else lam_max
            if lam > 0.01:
                a2, b2 = vm.label_logits(question, (A, B), h, vm.grey); a3, b3 = vm.label_logits(question, (A, B), [], vm.grey)
                z = z - lam * ((b2 - a2) - (b3 - a3))
        elif mitig and t == 0:
            anc = clip(fr)
        lab = B if z > 0 else A
        if mitig and last is not None and lab != last: anc = clip(fr)
        last = lab; P.append(float(1 / (1 + np.exp(-z)))); answers.append(lab)
        hist.append((fr if mode in ("full", "img", "flip") else (None if mode == "txt" else None),
                     None if mode == "img" else (lab if mode != "flip" else (A if lab == B else B))))
        if mode == "txt": hist[-1] = (None, lab)
    return P, answers
