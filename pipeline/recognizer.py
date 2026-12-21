import os

import torch
import yaml
from PIL import Image

from khmer_data.preprocessing import Vocab
from khmer_data.recognition_dataset import image_to_tensor
from models.factory import build_model
from training.trainer import get_device


class Recognizer:
    """Loads a trained recognition experiment dir (config.yaml, vocab.json, best.pt)."""
    def __init__(self, exp_dir, ckpt="best.pt", device=None, batch_size=32):
        self.device = device or get_device()
        cfg = yaml.safe_load(open(os.path.join(exp_dir, "config.yaml")))
        self.vocab = Vocab.load(os.path.join(exp_dir, "vocab.json"))
        self.model = build_model(cfg, self.vocab, load_pretrained=False)   # weights come from the checkpoint
        self.model.load_state_dict(torch.load(os.path.join(exp_dir, ckpt), map_location="cpu")["model"])
        self.model.to(self.device).eval()
        self.h, self.w, self.bs = cfg["data"]["img_h"], cfg["data"]["img_w"], batch_size

    @torch.no_grad()
    def recognize(self, crops):
        """crops: list of RGB uint8 arrays. Returns [(text, confidence)]."""
        out = []
        for i in range(0, len(crops), self.bs):
            x = torch.stack([image_to_tensor(Image.fromarray(c).convert("RGB"), self.h, self.w)
                             for c in crops[i:i + self.bs]]).to(self.device)
            if getattr(self.model, "seq2seq", False):           # TrOCR: own decoding
                texts, confs = self.model.decode(x, return_conf=True)
                out += list(zip(texts, confs))
                continue
            conf, idx = self.model(x).float().softmax(-1).max(-1)
            for ids, cf in zip(idx.cpu(), conf.cpu()):
                nb = ids != 0
                out.append((self.vocab.decode_greedy(ids.tolist()),
                            float(cf[nb].mean()) if nb.any() else 0.0))
        return out
