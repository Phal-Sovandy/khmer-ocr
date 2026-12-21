"""Shared code for train_trocr.py and evaluate_trocr.py."""
import unicodedata

import regex
import torch
import yaml
from datasets import load_from_disk
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.models.trocr.modeling_trocr import TrOCRSinusoidalPositionalEmbedding

COENG = "\u17d2"
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(name_or_path):
    processor = TrOCRProcessor.from_pretrained(name_or_path)
    model = VisionEncoderDecoderModel.from_pretrained(name_or_path)
    # transformers 5.x workaround: the sinusoidal position table is a plain attribute,
    # so from_pretrained can leave it on the "meta" device. Rebuild it.
    for m in model.modules():
        if isinstance(m, TrOCRSinusoidalPositionalEmbedding):
            num, dim = m.weights.shape
            m.weights = m.get_embedding(num, dim, m.padding_idx).to("cpu")
    return processor, model


def set_generation(model, tokenizer, max_length, num_beams):
    start = model.generation_config.decoder_start_token_id
    if start is None:
        start = model.config.decoder_start_token_id
    if start is None:
        start = tokenizer.eos_token_id  # TrOCR checkpoints start from </s> (id 2)
    for cfg in (model.config, model.generation_config):
        cfg.decoder_start_token_id = start
        cfg.pad_token_id = tokenizer.pad_token_id
        cfg.eos_token_id = tokenizer.eos_token_id
    g = model.generation_config
    g.max_length, g.max_new_tokens, g.num_beams, g.use_cache = max_length, None, num_beams, True
    if num_beams == 1:
        g.early_stopping, g.length_penalty, g.no_repeat_ngram_size = False, 1.0, 0


class LineDataset(torch.utils.data.Dataset):
    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = row["image"].convert("RGBA")
        white = Image.new("RGBA", image.size, "white")  # transparent pixels -> white, not black
        image = Image.alpha_composite(white, image).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt").pixel_values[0]
        ids = self.processor.tokenizer(row["text"]).input_ids
        return {"pixel_values": pixels, "labels": ids}


def collate(batch):
    labels = [torch.tensor(b["labels"]) for b in batch]
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        # -100 is ignored by the loss
        "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def load_split(cfg, split):
    rows = load_from_disk(cfg["data"]["splits"])[split]
    limit = cfg["data"].get("limit")
    return rows.select(range(min(limit, len(rows)))) if limit else rows


def token_lengths(rows, tokenizer):
    return [len(ids) for ids in tokenizer(list(rows["text"])).input_ids]


# --- metrics ---------------------------------------------------------------
# Replace graphemes() with the segmentation in khmer_data/preprocessing.py so
# that CER here is directly comparable with A1.
def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(ZERO_WIDTH)
    return " ".join(text.split())


def graphemes(text):
    out = []
    for g in regex.findall(r"\X", text):
        if out and out[-1].endswith(COENG):  # keep subscript consonants with their base
            out[-1] += g
        else:
            out.append(g)
    return out


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(preds, refs):
    preds, refs = [normalize(p) for p in preds], [normalize(r) for r in refs]
    result = {}
    for name, split in (("cer", graphemes), ("wer", str.split)):
        errors = sum(edit_distance(split(p), split(r)) for p, r in zip(preds, refs))
        result[name] = errors / max(1, sum(len(split(r)) for r in refs))
    result["exact"] = sum(p == r for p, r in zip(preds, refs)) / max(1, len(refs))
    return result
