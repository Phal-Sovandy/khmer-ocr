"""Training-time augmentation for handwritten text lines (PIL only).

Every op keeps the text readable and the label unchanged. Each op fires with its own
probability, so most samples get a different mix. Uses Python's `random`, which the
DataLoader reseeds per worker, so workers don't repeat the same augmentations.
"""
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def _background(img):
    """Median colour of the border pixels: what to fill with after geometric ops."""
    g = img.convert("L")
    w, h = g.size
    px = [g.getpixel((x, y)) for x in range(0, w, max(1, w // 20)) for y in (0, h - 1)]
    px += [g.getpixel((x, y)) for y in range(0, h, max(1, h // 5)) for x in (0, w - 1)]
    v = sorted(px)[len(px) // 2]
    return (v, v, v)


def _affine(img, fill, max_rot, max_shear):
    """Small rotation + horizontal shear (slant), canvas expanded so nothing is cut off."""
    shear = random.uniform(-max_shear, max_shear)
    w, h = img.size
    if shear:
        extra = int(abs(shear) * h)
        img = img.transform((w + extra, h), Image.AFFINE,
                            (1, shear, -extra if shear > 0 else 0, 0, 1, 0),
                            resample=Image.BICUBIC, fillcolor=fill)
    rot = random.uniform(-max_rot, max_rot)
    if rot:
        img = img.rotate(rot, resample=Image.BICUBIC, expand=True, fillcolor=fill)
    return img


def _pad(img, fill, max_frac=0.08):
    """Random margin on each side, so text position and size vary inside the crop."""
    h = img.size[1]
    l, r = (random.randint(0, int(max_frac * h * 2)) for _ in range(2))
    t, b = (random.randint(0, int(max_frac * h)) for _ in range(2))
    return ImageOps.expand(img, (l, t, r, b), fill=fill)


def _stroke(img):
    """Thicker or thinner pen strokes (assumes dark ink on light paper)."""
    f = ImageFilter.MinFilter(3) if random.random() < 0.5 else ImageFilter.MaxFilter(3)
    return img.filter(f)


def _noise(img, sigma):
    a = np.asarray(img, dtype=np.float32)
    a += np.random.default_rng(random.getrandbits(32)).normal(0, sigma, a.shape)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


class LineAugment:
    """Call on a PIL RGB image before `image_to_tensor`. Strengths are kept mild on purpose:
    Khmer diacritics and subscripts are small, and strong distortion can erase them."""
    def __init__(self, p=0.8, max_rot=3.0, max_shear=0.3, width_scale=(0.8, 1.2)):
        self.p, self.max_rot, self.max_shear, self.width_scale = p, max_rot, max_shear, width_scale

    def __call__(self, img):
        if random.random() > self.p:               # keep some clean samples
            return img
        img = img.convert("RGB")
        fill = _background(img)
        if random.random() < 0.5:
            img = _affine(img, fill, self.max_rot, self.max_shear)
        if random.random() < 0.5:                  # writing narrower / wider
            w, h = img.size
            img = img.resize((max(1, round(w * random.uniform(*self.width_scale))), h),
                             Image.BICUBIC)
        if random.random() < 0.5:
            img = _pad(img, fill)
        if img.size[1] >= 64 and random.random() < 0.2:   # 3px filter erases strokes on small crops
            img = _stroke(img)
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.2:
            img = _noise(img, random.uniform(3, 12))
        if random.random() < 0.1:                  # drop colour (ink colour shouldn't matter)
            img = ImageOps.grayscale(img).convert("RGB")
        return img
