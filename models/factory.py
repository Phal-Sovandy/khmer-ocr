"""Model construction shared by training, evaluation, pretraining and the OCR pipeline.

Config keys (cfg["model"]):
    arch:            svtr (A1, default) | wavenet_svtr (A2) | trocr (reference model, models/trocr.py)
                     other members' CTC models: crnn (models/crnn.py) | cnn_bilstm (models/cnn_bilstm.py)
                     | resnet_crnn (models/resnet_crnn.py)
    hidden_size:     BiLSTM size (crnn, cnn_bilstm, resnet_crnn)
    pretrained:      ImageNet backbone weights (resnet_crnn, default true) | Hugging Face model id (trocr)
    backbone_lr:     separate learning rate for the pretrained backbone (resnet_crnn)
    variant:         tiny | small            (svtr, wavenet_svtr; only tiny is reported)
    drop_path_rate:  float
    wavenet:         dict of WaveNet-SVTR options (see models/wavenet_svtr.py)
    init_from:       optional path to a pretrained encoder checkpoint (B/C fine-tuning)

Encoder interface (both architectures): model.encoder(img) -> (B, T, out_dim), with
model.encoder.out_dim. Contrastive pretraining trains only the encoder and transfers it here.
TrOCR is not CTC (model.seq2seq = True: it has its own loss/decode) and has no such encoder interface.
"""
import torch
import torch.nn.functional as F

from models.svtr import SVTRBackbone, SVTRRecognizer, svtr_tiny, svtr_small

VARIANTS = {"tiny": svtr_tiny, "small": svtr_small}


def _arch(cfg):
    return cfg["model"].get("arch", "svtr")


def build_model(cfg, vocab, img_size=None, load_pretrained=True):
    """Full recognizer (encoder + CTC head). img_size defaults to (data.img_h, data.img_w)."""
    d, m = cfg["data"], cfg["model"]
    img_size = tuple(img_size or (d["img_h"], d["img_w"]))
    n = vocab if isinstance(vocab, int) else len(vocab)
    if _arch(cfg) == "svtr":
        model = SVTRRecognizer(VARIANTS[m.get("variant", "tiny")](
            img_size=img_size, drop_path_rate=m["drop_path_rate"]), num_classes=n)
    elif _arch(cfg) == "wavenet_svtr":
        from models.wavenet_svtr import build_wavenet_svtr
        model = build_wavenet_svtr(m, img_size, n)
    elif _arch(cfg) == "crnn":
        from models.crnn import CRNNRecognizer
        model = CRNNRecognizer(n, m.get("hidden_size", 256), img_size[0])
    elif _arch(cfg) == "cnn_bilstm":
        from models.cnn_bilstm import CNNBiLSTMRecognizer
        model = CNNBiLSTMRecognizer(n, img_size[0], m.get("hidden_size", 256))
    elif _arch(cfg) == "resnet_crnn":
        from models.resnet_crnn import ResNetCRNNRecognizer      # ImageNet weights only when training
        model = ResNetCRNNRecognizer(n, m.get("hidden_size", 128),
                                     pretrained=load_pretrained and m.get("pretrained", True))
    elif _arch(cfg) == "trocr":
        from models.trocr import TrOCRRecognizer        # needs transformers; own tokenizer, so vocab is unused
        return TrOCRRecognizer.from_config(m, load_weights=load_pretrained)   # False: weights from our checkpoint
    else:
        raise ValueError(f"unknown model.arch: {_arch(cfg)}")
    if load_pretrained and m.get("init_from"):
        load_encoder(model.encoder, m["init_from"])
    return model


def build_encoder(cfg, img_size):
    """Encoder only, for contrastive pretraining (no CTC head, no vocab needed)."""
    return build_model(cfg, 2, img_size=img_size, load_pretrained=False).encoder


def save_encoder(encoder, path, cfg, img_size, **extra):
    torch.save({"encoder": encoder.state_dict(), "arch": _arch(cfg), "img_size": list(img_size),
                "cfg": cfg, **extra}, path)


def _resize_pos_embed(pe, src_hw, dst_hw):
    """(1, Hs*Ws, C) -> (1, Hd*Wd, C) by bicubic interpolation over the 2D token grid."""
    C = pe.shape[-1]
    g = pe.reshape(1, src_hw[0], src_hw[1], C).permute(0, 3, 1, 2)
    g = F.interpolate(g, size=dst_hw, mode="bicubic", align_corners=False)
    return g.permute(0, 2, 3, 1).reshape(1, dst_hw[0] * dst_hw[1], C)


def load_encoder(encoder, path, verbose=True):
    """Load pretrained encoder weights. A pos_embed trained at another input size (e.g. grapheme
    crops) is interpolated to this encoder's token grid. Any other mismatch is an error."""
    ck = torch.load(path, map_location="cpu")
    sd = ck["encoder"]
    own = encoder.state_dict()
    if "pos_embed" in sd and sd["pos_embed"].shape != own["pos_embed"].shape:
        src_hw = tuple(s // 4 for s in ck["img_size"])
        sd = dict(sd, pos_embed=_resize_pos_embed(sd["pos_embed"], src_hw, encoder.pos_hw))
    missing, unexpected = encoder.load_state_dict(sd, strict=False)
    # local-attention masks are non-persistent buffers, so only real weights can be missing
    if missing or unexpected:
        raise RuntimeError(f"encoder mismatch loading {path}: missing={missing} unexpected={unexpected}")
    if verbose:
        print(f"loaded pretrained encoder from {path} (pretrained at {ck['img_size']})")
    return ck
