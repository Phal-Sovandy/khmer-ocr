from models.crnn import CRNNRecognizer
from models.svtr import SVTRRecognizer, svtr_tiny, svtr_small

VARIANTS = {"tiny": svtr_tiny, "small": svtr_small}


def build_model(cfg, vocab):
    d = cfg["data"]
    model_cfg = cfg["model"]
    if model_cfg.get("architecture", "svtr") == "crnn":
        return CRNNRecognizer(
            num_classes=len(vocab),
            hidden_size=model_cfg.get("hidden_size", 256),
        )

    scfg = VARIANTS[model_cfg["variant"]](
        img_size=(d["img_h"], d["img_w"]), drop_path_rate=model_cfg["drop_path_rate"])
    return SVTRRecognizer(scfg, num_classes=len(vocab))
