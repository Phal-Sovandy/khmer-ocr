import torch

from detection.dataset import resize_pad, to_tensor
from detection.model import build_detector
from detection.postprocess import DBPostProcess


class DBDetector:
    """Inference wrapper. Checkpoints are self-contained (state dict + config)."""
    def __init__(self, model, cfg, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.size = cfg["data"]["size"]
        p = cfg["post"]
        self.post = DBPostProcess(p["thresh"], p["box_thresh"], p["unclip_ratio"], p["min_size"])

    @classmethod
    def from_checkpoint(cls, path, device=None):
        ck = torch.load(path, map_location="cpu")
        model = build_detector(ck["cfg"]["model"], pretrained=False)
        model.load_state_dict(ck["model"])
        return cls(model, ck["cfg"], device)

    @torch.no_grad()
    def detect(self, img_rgb):
        """img_rgb: HxWx3 uint8. Returns [{'box': 4x2 (TL,TR,BR,BL), 'score': float}]."""
        self.model.eval()
        pad, s = resize_pad(img_rgb, self.size)
        x = torch.from_numpy(to_tensor(pad))[None].to(self.device)
        prob = self.model(x)["prob"][0, 0].cpu().numpy()
        return self.post(prob, s, img_rgb.shape[:2])
