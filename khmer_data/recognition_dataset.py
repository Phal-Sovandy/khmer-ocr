import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

from khmer_data.augmentation import LineAugment


def image_to_tensor(img, h, w):
    """PIL RGB -> (3,h,w) tensor. Resize to height h keeping aspect ratio, right-pad to w.
    Single source of truth for recognition preprocessing (training, eval AND the OCR pipeline)."""
    iw, ih = img.size
    nw = max(1, min(w, round(iw * h / ih)))
    img = img.resize((nw, h), Image.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    x = torch.zeros(3, h, w)
    x[:, :, :nw] = torch.from_numpy(arr).permute(2, 0, 1)
    return x


class RecognitionDataset(Dataset):
    """Samples whose label is longer than max_len (= CTC time steps) are dropped and counted."""
    def __init__(self, rows, root, vocab, img_h=32, img_w=400, max_len=None, augment=False):
        self.root, self.vocab, self.h, self.w = root, vocab, img_h, img_w
        self.aug = LineAugment() if augment else None
        self.items, self.skipped = [], 0
        for path, text in rows:
            ids = vocab.encode(text)
            if not ids or (max_len and len(ids) > max_len):
                self.skipped += 1
                continue
            self.items.append((path, text, ids))

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        img = Image.open(os.path.join(self.root, path)).convert("RGB")
        if self.aug:
            img = self.aug(img)
        return image_to_tensor(img, self.h, self.w)

    def __getitem__(self, i):
        path, text, ids = self.items[i]
        return self._load(path), torch.tensor(ids, dtype=torch.long), text


def collate(batch):
    imgs, tgts, texts = zip(*batch)
    return (torch.stack(imgs), torch.cat(tgts),
            torch.tensor([len(t) for t in tgts], dtype=torch.long), list(texts))

class HFRecognitionDataset(Dataset):
    """Reads a Hugging Face dataset with columns image (PIL) and text (already normalized)."""
    def __init__(self, hf_ds, vocab, img_h=32, img_w=400, augment=False):
        self.ds = hf_ds.select_columns(["image", "text"])
        self.vocab, self.h, self.w = vocab, img_h, img_w
        self.aug = LineAugment() if augment else None

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[i]
        ids = self.vocab.encode(row["text"])
        img = row["image"].convert("RGB")
        if self.aug:                                       # training split only
            img = self.aug(img)
        return (image_to_tensor(img, self.h, self.w),
                torch.tensor(ids, dtype=torch.long), row["text"])