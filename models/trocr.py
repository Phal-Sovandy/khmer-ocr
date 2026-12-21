"""TrOCR (pretrained ViT encoder + Transformer decoder from Hugging Face) as a recognizer in our pipeline.

Reference model, not part of A/B/C: a large pretrained model fine-tuned on the same data, with the same
trainer, checkpoints and evaluation as SVTR. Only the model differs.

Unlike SVTR it is not CTC: it has its own BPE tokenizer and decodes autoregressively, so it does not
return CTC logits. Instead it provides
    loss(imgs, texts)   cross-entropy with teacher forcing (scalar)
    decode(imgs)        predicted strings (greedy, or beam search with num_beams > 1)
and training/trainer.py, scripts/evaluate.py and pipeline/recognizer.py call these when model.seq2seq is True.
Our grapheme Vocab is still built by scripts/train.py (evaluation reads it), but TrOCR does not use it.

Images come from our preprocessing (khmer_data/recognition_dataset.image_to_tensor): RGB scaled to [-1, 1].
TrOCR's ViT uses the same normalization (mean 0.5, std 0.5); any other is converted here. Set data.img_h and
data.img_w to the encoder's input size (384 x 384) so nothing is resized twice; other sizes are resized here.

Config keys (cfg["model"]):
    arch: trocr
    pretrained:              Hugging Face model id or local dir (default microsoft/trocr-base-handwritten)
    max_target_length:       label cap in decoder TOKENS, not graphemes (Khmer needs several tokens per
                             grapheme); longer training labels are truncated. At most 510 (512 positions).
    num_beams:               1 = greedy decoding
    gradient_checkpointing:  true to trade compute for GPU memory
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_PRETRAINED = "microsoft/trocr-base-handwritten"


class TrOCRRecognizer(nn.Module):
    seq2seq = True        # brings its own loss and decoding (no CTC)

    def __init__(self, pretrained=DEFAULT_PRETRAINED, max_target_length=510, num_beams=1,
                 gradient_checkpointing=False, load_weights=True):
        super().__init__()
        from transformers import TrOCRProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel
        processor = TrOCRProcessor.from_pretrained(pretrained)
        self.tokenizer = processor.tokenizer
        if load_weights:
            self.model = VisionEncoderDecoderModel.from_pretrained(pretrained)
        else:                                     # weights come from our own checkpoint (evaluation)
            self.model = VisionEncoderDecoderModel(VisionEncoderDecoderConfig.from_pretrained(pretrained))
        _fix_sinusoidal_positions(self.model)
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        ip = processor.image_processor
        self.img_size = (ip.size["height"], ip.size["width"])
        self.register_buffer("mean", torch.tensor(ip.image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(ip.image_std).view(1, 3, 1, 1), persistent=False)
        self.max_len = min(max_target_length, self.model.config.decoder.max_position_embeddings - 2)
        self._set_generation(num_beams)

    @classmethod
    def from_config(cls, m, load_weights=True):
        """m = cfg["model"]."""
        return cls(m.get("pretrained", DEFAULT_PRETRAINED), m.get("max_target_length", 510),
                   m.get("num_beams", 1), m.get("gradient_checkpointing", False), load_weights)

    def _set_generation(self, num_beams):
        tok, cfg = self.tokenizer, self.model.config
        start = self.model.generation_config.decoder_start_token_id or cfg.decoder_start_token_id
        if start is None:
            start = tok.eos_token_id              # TrOCR checkpoints start decoding from </s> (id 2)
        for c in (cfg, self.model.generation_config):
            c.decoder_start_token_id, c.pad_token_id, c.eos_token_id = start, tok.pad_token_id, tok.eos_token_id
        g = self.model.generation_config
        g.max_length, g.max_new_tokens, g.num_beams, g.use_cache = self.max_len, None, num_beams, True
        if num_beams == 1:
            g.early_stopping, g.length_penalty, g.no_repeat_ngram_size = False, 1.0, 0

    def _pixels(self, imgs):
        """Our [-1, 1] image tensor -> TrOCR pixel_values (encoder size, encoder normalization)."""
        x = imgs
        if tuple(x.shape[-2:]) != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode="bicubic", align_corners=False)
        return (x * 0.5 + 0.5 - self.mean) / self.std

    def labels(self, texts):
        """Token ids (<s> text </s>), truncated to max_len, padding = -100 (ignored by the loss)."""
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_len, padding=True,
                             return_tensors="pt")
        return enc.input_ids.masked_fill(enc.attention_mask == 0, -100)

    def loss(self, imgs, texts):
        labels = self.labels(texts).to(imgs.device)
        return self.model(pixel_values=self._pixels(imgs), labels=labels).loss

    @torch.no_grad()
    def decode(self, imgs, return_conf=False):
        """Predicted strings; with return_conf also a confidence in [0, 1] per line: the mean max-probability
        per generated token (greedy), or the length-normalized sequence probability (beam search)."""
        out = self.model.generate(pixel_values=self._pixels(imgs), return_dict_in_generate=True,
                                  output_scores=return_conf)
        texts = self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        if not return_conf:
            return texts
        if getattr(out, "sequences_scores", None) is not None:      # beam search: per-beam scores differ
            return texts, out.sequences_scores.float().exp().tolist()
        probs = torch.stack(out.scores, 1).float().softmax(-1).max(-1).values      # (B, steps)
        live = out.sequences[:, 1:1 + probs.size(1)] != self.tokenizer.pad_token_id
        conf = (probs * live).sum(1) / live.sum(1).clamp(min=1)
        return texts, conf.tolist()

    def forward(self, imgs, texts=None):
        """With texts: training loss. Without: generated token ids (used e.g. for speed benchmarks)."""
        if texts is not None:
            return self.loss(imgs, texts)
        return self.model.generate(pixel_values=self._pixels(imgs))


def _fix_sinusoidal_positions(model):
    """transformers 5.x: the decoder's sinusoidal position table is a plain attribute (not a parameter
    or buffer), so from_pretrained can leave it on the 'meta' device. Rebuild it."""
    from transformers.models.trocr.modeling_trocr import TrOCRSinusoidalPositionalEmbedding
    for m in model.modules():
        if isinstance(m, TrOCRSinusoidalPositionalEmbedding):
            num, dim = m.weights.shape
            m.weights = m.get_embedding(num, dim, m.padding_idx).to("cpu")
