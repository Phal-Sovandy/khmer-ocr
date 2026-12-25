"""Grapheme-level contrastive dataset (contrastive pretraining, strategy B; next steps).

Reads an HF dataset with columns image (PIL) and grapheme (str), e.g. data/built/synth_graphemes_v1
made by scripts/data/generate_synthetic.py --mode graphemes. Each item is two independently augmented
views plus an integer grapheme id; every sample with the same grapheme id is a positive.

The images are full rendered grapheme clusters (base + subscripts + vowels + signs), checked for
completeness at generation time, and ContrastiveAugment never crops into the ink box, so a view
always shows the whole cluster.
"""
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from khmer_data.augmentation import ContrastiveAugment
from khmer_data.recognition_dataset import image_to_tensor


class CharacterContrastiveDataset(Dataset):
    """item -> (view1 FloatTensor(3,h,w), view2 FloatTensor(3,h,w), gid int)

    augment: True (ContrastiveAugment.char()), False (no augmentation, both views identical),
             or any callable PIL -> PIL.
    cross_sample: probability that view2 comes from a *different* rendering of the same grapheme
             (another font / variant) instead of the same image. Teaches font invariance; 0 = the
             classic "two views of one image".
    grapheme_to_id: pass a mapping to share ids across datasets; default = sorted graphemes."""

    def __init__(self, hf_ds, img_h=48, img_w=96, augment=True, cross_sample=0.5,
                 grapheme_to_id=None):
        self.ds = hf_ds.select_columns(["image", "grapheme"])
        self.h, self.w = img_h, img_w
        if augment is True:
            self.aug = ContrastiveAugment.char()
        else:
            self.aug = augment or None
        self.cross_sample = cross_sample
        graphemes = self.ds["grapheme"]
        self.grapheme_to_id = dict(grapheme_to_id) if grapheme_to_id else \
            {g: i for i, g in enumerate(sorted(set(graphemes)))}
        self.id_to_grapheme = {i: g for g, i in self.grapheme_to_id.items()}
        self.labels = [self.grapheme_to_id[g] for g in graphemes]
        self.by_label = {}
        for i, l in enumerate(self.labels):
            self.by_label.setdefault(l, []).append(i)

    @property
    def num_classes(self):
        return len(self.grapheme_to_id)

    def __len__(self):
        return len(self.labels)

    def _view(self, img):
        img = img.convert("RGB")
        if self.aug:
            img = self.aug(img)
        return image_to_tensor(img, self.h, self.w)

    def __getitem__(self, i):
        gid = self.labels[i]
        img1 = self.ds[i]["image"]
        j = i
        if self.cross_sample and random.random() < self.cross_sample:
            same = self.by_label[gid]
            if len(same) > 1:
                j = random.choice(same)
        img2 = img1 if j == i else self.ds[j]["image"]
        return self._view(img1), self._view(img2), gid


def make_balanced_sampler(dataset, num_samples=None, power=1.0):
    """WeightedRandomSampler that draws every grapheme about equally often (power=1) or partly
    rebalanced (0 < power < 1: weight = count**-power). Rare graphemes (subscript combinations
    that appear a handful of times) otherwise almost never meet each other in a batch."""
    labels = dataset.labels
    counts = Counter(labels)
    w = torch.tensor([counts[l] ** -power for l in labels], dtype=torch.double)
    return WeightedRandomSampler(w, num_samples or len(labels), replacement=True)
