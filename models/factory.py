from models.svtr import SVTRRecognizer, svtr_tiny, svtr_small

VARIANTS = {"tiny": svtr_tiny, "small": svtr_small}


def build_model(cfg, vocab):
    d = cfg["data"]
    scfg = VARIANTS[cfg["model"]["variant"]](
        img_size=(d["img_h"], d["img_w"]), drop_path_rate=cfg["model"]["drop_path_rate"])
    return SVTRRecognizer(scfg, num_classes=len(vocab))
