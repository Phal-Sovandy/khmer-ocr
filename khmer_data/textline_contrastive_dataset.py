"""Text-line-level contrastive dataset (contrastive pretraining, strategy C; next steps).

Two augmented views of the same text line are a positive pair. Each item carries `tid`, an integer
id per distinct *normalized* text: duplicate lines (in one source or across sources, e.g. a real
train line and its synthetic rendering) share a tid, so the loss can mask them instead of treating
them as negatives. Rows without text (unlabeled images) each get their own unique id.

LEAKAGE: pass the TRAIN split and/or synthetic lines (data/built/synth_lines_v1) only, never
val/test.
"""
import random

from torch.utils.data import Dataset

from khmer_data.augmentation import ContrastiveAugment
from khmer_data.preprocessing import normalize
from khmer_data.recognition_dataset import image_to_tensor


class TextlineContrastiveDataset(Dataset):
    """item -> (view1 FloatTensor(3,h,w), view2 FloatTensor(3,h,w), tid int)

    sources: list of HF datasets with an `image` column and optionally `text`.
    augment: True (ContrastiveAugment.line()), False, or any callable PIL -> PIL.
    cross_sample: probability that view2 is a different image with the same text (e.g. synthetic
             rendering vs. real handwriting); 0 = two views of the same image."""

    def __init__(self, sources, img_h=48, img_w=1100, augment=True, cross_sample=0.0):
        self.h, self.w = img_h, img_w
        if augment is True:
            self.aug = ContrastiveAugment.line()
        else:
            self.aug = augment or None
        self.cross_sample = cross_sample
        self.sources, self.index, self.labels = [], [], []
        self.text_to_id = {}
        unlabeled = []                               # positions that need a unique id
        for si, ds in enumerate(sources):
            has_text = "text" in ds.column_names
            ds = ds.select_columns(["image", "text"] if has_text else ["image"])
            self.sources.append(ds)
            texts = ds["text"] if has_text else [None] * len(ds)
            for i, t in enumerate(texts):
                t = normalize(t) if isinstance(t, str) else ""
                self.index.append((si, i))
                if t:
                    self.labels.append(self.text_to_id.setdefault(t, len(self.text_to_id)))
                else:
                    unlabeled.append(len(self.labels))
                    self.labels.append(-1)
        nxt = len(self.text_to_id)                   # unlabeled ids come after all text ids
        for k, pos in enumerate(unlabeled):
            self.labels[pos] = nxt + k
        self.num_ids = nxt + len(unlabeled)
        self.by_label = {}
        if cross_sample:
            for pos, l in enumerate(self.labels):
                self.by_label.setdefault(l, []).append(pos)

    def __len__(self):
        return len(self.index)

    def _image(self, pos):
        si, i = self.index[pos]
        return self.sources[si][i]["image"]

    def _view(self, img):
        img = img.convert("RGB")
        if self.aug:
            img = self.aug(img)
        return image_to_tensor(img, self.h, self.w)

    def __getitem__(self, pos):
        tid = self.labels[pos]
        img1 = self._image(pos)
        other = pos
        if self.cross_sample and random.random() < self.cross_sample:
            same = self.by_label.get(tid, [pos])
            if len(same) > 1:
                other = random.choice(same)
        img2 = img1 if other == pos else self._image(other)
        return self._view(img1), self._view(img2), tid
