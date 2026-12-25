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


# ---------------------------------------------------------------------------
# Contrastive views (contrastive pretraining). LineAugment above is unchanged.
# ---------------------------------------------------------------------------

def _ink_bbox(img, fill, thr=50):
    """Box (x0, y0, x1, y1) of pixels that differ from the background by more than `thr`."""
    g = np.asarray(img.convert("L"), dtype=np.int16)
    m = np.abs(g - int(fill[0])) > thr
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if not len(xs):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _safe_crop(img, fill, max_frac):
    """Crop jitter that only removes background: never cuts into the ink box, so no
    subscript, vowel sign or diacritic can be cut off. Keeps a 1px margin around the ink."""
    box = _ink_bbox(img, fill)
    if box is None:
        return img
    w, h = img.size
    x0, y0, x1, y1 = box
    lim_x, lim_y = max_frac * h * 2, max_frac * h
    l = random.randint(0, max(0, int(min(x0 - 1, lim_x))))
    r = random.randint(0, max(0, int(min(w - x1 - 1, lim_x))))
    t = random.randint(0, max(0, int(min(y0 - 1, lim_y))))
    b = random.randint(0, max(0, int(min(h - y1 - 1, lim_y))))
    return img.crop((l, t, w - r, h - b))


def _perspective_coeffs(out_pts, in_pts):
    """PIL PERSPECTIVE data mapping output points -> input points."""
    a, rhs = [], []
    for (x, y), (u, v) in zip(out_pts, in_pts):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    return np.linalg.solve(np.asarray(a, float), np.asarray(rhs, float)).tolist()


def _perspective(img, fill, mag):
    """Mild perspective warp that cannot cut content: pad by m, then move each source corner
    inward by at most m. The source quad always contains the original (unpadded) image."""
    w, h = img.size
    m = max(1, int(mag * min(w, 4 * h)))
    img = ImageOps.expand(img, (m, m, m, m), fill=fill)
    W, H = img.size
    out_pts = [(0, 0), (W, 0), (W, H), (0, H)]
    sx, sy = (1, -1, -1, 1), (1, 1, -1, -1)
    in_pts = [(x + s * random.uniform(0, m), y + t * random.uniform(0, m))
              for (x, y), s, t in zip(out_pts, sx, sy)]
    return img.transform((W, H), Image.PERSPECTIVE, _perspective_coeffs(out_pts, in_pts),
                         resample=Image.BICUBIC, fillcolor=fill)


def _stroke_safe(img):
    """Erosion / dilation that stays gentle on small crops: below 64px the 3px filter is run
    at 2x resolution (~1.5px effective) so thin Khmer marks are not erased."""
    w, h = img.size
    if h >= 64:
        return _stroke(img)
    big = img.resize((w * 2, h * 2), Image.BICUBIC)
    return _stroke(big).resize((w, h), Image.BICUBIC)


class ContrastiveAugment:
    """Stronger than LineAugment, used to make the two views of a contrastive pair.

    Everything geometric is content-preserving: crop jitter only removes background outside the
    ink box, rotation/shear expand the canvas, perspective pads first, scale changes are
    aspect/zoom-out only. `strength` scales every magnitude and probability (1.0 = preset).
    Assumes dark ink on a lighter background (true for the handwriting and synthetic data).
    Presets: ContrastiveAugment.char() for grapheme crops, ContrastiveAugment.line() for lines."""

    def __init__(self, strength=1.0, max_rot=4.0, max_shear=0.3, width_scale=(0.8, 1.25),
                 zoom_out=0.2, crop_frac=0.1, perspective=0.05, blur=(0.3, 1.2),
                 noise=(3, 15), contrast=(0.5, 1.5), brightness=(0.75, 1.25),
                 p_affine=0.7, p_persp=0.4, p_scale=0.6, p_stroke=0.25, p_blur=0.4,
                 p_color=0.8, p_noise=0.4, p_gray=0.3):
        s = float(strength)
        self.s = s
        self.max_rot, self.max_shear = max_rot * s, max_shear * s
        self.width_scale = (1 - (1 - width_scale[0]) * s, 1 + (width_scale[1] - 1) * s)
        self.zoom_out, self.crop_frac, self.perspective = zoom_out * s, crop_frac * s, perspective * s
        self.blur = (blur[0], blur[0] + (blur[1] - blur[0]) * s)
        self.noise = (noise[0], noise[0] + (noise[1] - noise[0]) * s)
        self.contrast = (1 - (1 - contrast[0]) * s, 1 + (contrast[1] - 1) * s)
        self.brightness = (1 - (1 - brightness[0]) * s, 1 + (brightness[1] - 1) * s)
        p = lambda x: min(1.0, x * s)
        self.p_affine, self.p_persp, self.p_scale = p(p_affine), p(p_persp), p(p_scale)
        self.p_stroke, self.p_blur, self.p_color = p(p_stroke), p(p_blur), p(p_color)
        self.p_noise, self.p_gray = p(p_noise), p(p_gray)

    @classmethod
    def char(cls, strength=1.0):
        """Grapheme crops: rotation/perspective can be larger, the crop is small and squarish."""
        return cls(strength, max_rot=8.0, max_shear=0.35, width_scale=(0.75, 1.3), zoom_out=0.3,
                   crop_frac=0.15, perspective=0.08, blur=(0.3, 1.0), noise=(3, 15))

    @classmethod
    def line(cls, strength=1.0):
        """Text lines: long and thin, so rotation stays small (2 deg over 800px is a lot)."""
        return cls(strength, max_rot=2.5, max_shear=0.35, width_scale=(0.75, 1.3), zoom_out=0.15,
                   crop_frac=0.08, perspective=0.04, blur=(0.3, 1.2), noise=(3, 15))

    def __call__(self, img):
        img = img.convert("RGB")
        fill = _background(img)
        img = _safe_crop(img, fill, self.crop_frac)
        if random.random() < self.p_affine:
            img = _affine(img, fill, self.max_rot, self.max_shear)
        if self.perspective > 0 and random.random() < self.p_persp:
            img = _perspective(img, fill, self.perspective)
        if random.random() < self.p_scale:                      # aspect change
            w, h = img.size
            img = img.resize((max(1, round(w * random.uniform(*self.width_scale))), h),
                             Image.BICUBIC)
        if self.zoom_out > 0 and random.random() < self.p_scale:  # smaller content in the frame
            w, h = img.size
            z = random.uniform(0, self.zoom_out)
            t, b = (random.randint(0, int(z * h)) for _ in range(2))
            l, r = (random.randint(0, int(z * h * 2)) for _ in range(2))
            img = ImageOps.expand(img, (l, t, r, b), fill=fill)
        if random.random() < self.p_stroke:
            img = _stroke_safe(img)
        if random.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(*self.blur)))
        if random.random() < self.p_color:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(*self.contrast))
            img = ImageEnhance.Brightness(img).enhance(random.uniform(*self.brightness))
        if random.random() < self.p_noise:
            img = _noise(img, random.uniform(*self.noise))
        if random.random() < self.p_gray:
            img = ImageOps.grayscale(img).convert("RGB")
        return img
