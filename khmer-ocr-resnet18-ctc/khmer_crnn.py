"""
Khmer handwritten line OCR: CRNN + CTC (laptop friendly, no extra data).

Setup:
    pip install torch torchvision pandas pillow editdistance numpy
    (optional, for Khmer word-segmented WER: pip install khmernltk)

Usage (DATA = folder containing train/ val/ test/ each with metadata.csv):
    python khmer_crnn.py explore --data DATA
    python khmer_crnn.py train   --data DATA --out runs/aug  [--no_aug]
    python khmer_crnn.py test    --data DATA --out runs/aug   # run ONCE at the end
"""
import argparse, json, os, random, time, unicodedata
from collections import Counter

import editdistance
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

nfc = lambda s: unicodedata.normalize("NFC", str(s))
H = 48          # image height fed to the network
MAX_W = 1200    # cap on width (keeps memory low on a laptop)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(data, split):
    csv_path = os.path.join(data, split, "metadata.csv")
    df = pd.read_csv(csv_path, encoding="utf-8")
    df["text"] = df["text"].fillna("").map(nfc)
    df["path"] = df["file_name"].map(lambda f: os.path.join(data, split, f))
    return df


# ----------------------------------------------------------------- explore
def explore(a):
    tr, va, te = (load_split(a.data, s) for s in ["train", "val", "test"])
    for name, df in [("train", tr), ("val", va), ("test", te)]:
        print(f"\n=== {name}: {len(df)} lines, {df.page_id.nunique()} pages, "
              f"{df.writer_id.nunique()} writers")
        print("script:", df.script.value_counts().to_dict())
        print("legibility:", df.legibility.value_counts().sort_index().to_dict())
        if "tier" in df.columns:
            print("tier:", df.tier.value_counts().to_dict())
        L = df.text.str.len()
        print(f"text length (code points): min {L.min()} / median {L.median()} / "
              f"mean {L.mean():.1f} / max {L.max()}")
        print("empty labels:", int((L == 0).sum()))

    # image sizes and CTC feasibility
    ws, hs, ratios = [], [], []
    for p in tr.path:
        with Image.open(p) as im:
            w, h = im.size
        ws.append(w); hs.append(h); ratios.append(w / h)
    print(f"\nimage w: {np.min(ws)}-{np.max(ws)} (median {np.median(ws):.0f}); "
          f"h: {np.min(hs)}-{np.max(hs)} (median {np.median(hs):.0f})")
    new_w = np.array(ratios) * H
    print(f"width after resize to H={H}: median {np.median(new_w):.0f}, "
          f"max {new_w.max():.0f}, >{MAX_W} (will be squashed): {(new_w > MAX_W).sum()}")
    T_steps = np.minimum(new_w, MAX_W) // 4
    tl = tr.text.str.len().values
    bad = (T_steps < tl)
    print(f"lines where CTC time steps < label length (unlearnable): {bad.sum()}")

    # vocabulary
    cnt = Counter("".join(tr.text))
    print(f"\ntrain vocab: {len(cnt)} code points")
    print("top 30:", cnt.most_common(30))
    rare = [c for c, n in cnt.items() if n < 5]
    print(f"code points seen <5 times in train: {len(rare)}")
    for name, df in [("val", va), ("test", te)]:
        chars = Counter("".join(df.text))
        oov = {c: n for c, n in chars.items() if c not in cnt}
        tot = sum(chars.values())
        print(f"{name} OOV code points: {len(oov)} "
              f"({sum(oov.values())}/{tot} = {100*sum(oov.values())/tot:.2f}% of chars) {oov}")

    # writers per split must not overlap
    w = [set(d.writer_id) for d in (tr, va, te)]
    print("\nwriter overlap train/val, train/test, val/test:",
          len(w[0] & w[1]), len(w[0] & w[2]), len(w[1] & w[2]))
    print("\n5 random train samples:")
    for _, r in tr.sample(5, random_state=0).iterrows():
        print(f"  [{r.script}, leg={r.legibility}] {r.text}")


# ----------------------------------------------------------------- data
class Vocab:
    def __init__(self, chars):
        self.itos = ["<blank>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts):
        return cls(sorted(set("".join(texts))))

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]  # unseen chars dropped

    def decode_greedy(self, ids):
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.itos[i])
            prev = i
        return "".join(out)


def _resized_width(w, h, stretch=1.0):
    nw = int(round(w * H / h * stretch / 4)) * 4  # multiple of 4
    return min(max(nw, 16), MAX_W)


class LineDS(Dataset):
    def __init__(self, df, vocab, train=False, aug=True, filter_ctc=False):
        self.vocab, self.train, self.aug = vocab, train, aug
        if filter_ctc:
            keep = []
            for _, r in df.iterrows():
                with Image.open(r.path) as im:
                    w, h = im.size
                # Check worst-case (shortest) width when augmented
                min_stretch = 0.8 if (train and aug) else 1.0
                in_steps = _resized_width(w, h, min_stretch) // 4
                target_len = len(vocab.encode(r.text))
                if target_len > 0 and in_steps >= target_len:
                    keep.append(True)
                else:
                    keep.append(False)
            dropped = len(df) - sum(keep)
            if dropped > 0:
                print(f"filtered {dropped} unlearnable/empty lines for CTC")
            df = df[keep]
        self.df = df.reset_index(drop=True)
        self.jit = T.ColorJitter(brightness=0.4, contrast=0.4)
        self.affine = T.RandomAffine(degrees=2, translate=(0.02, 0.08),
                                     scale=(0.9, 1.1), shear=(-8, 8), fill=255)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        with Image.open(r.path) as raw:
            img = raw.convert("L")
        w, h = img.size
        stretch = random.uniform(0.8, 1.2) if (self.train and self.aug) else 1.0
        nw = _resized_width(w, h, stretch)
        img = img.resize((nw, H), Image.BILINEAR)
        if self.train and self.aug:
            img = self.jit(img)
            img = self.affine(img)
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        x = (torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0 - 0.5) / 0.5
        y = torch.tensor(self.vocab.encode(r.text), dtype=torch.long)
        return x.unsqueeze(0), y, r.text, i


def collate(batch):
    maxw = max(b[0].shape[2] for b in batch)
    xs = torch.ones(len(batch), 1, H, maxw)  # pad with white (1.0 after norm)
    in_len = []
    for k, b in enumerate(batch):
        w = b[0].shape[2]
        xs[k, :, :, :w] = b[0]
        in_len.append(w // 4)
    ys = torch.cat([b[1] for b in batch])
    y_len = torch.tensor([len(b[1]) for b in batch])
    return xs, ys, torch.tensor(in_len), y_len, [b[2] for b in batch], [b[3] for b in batch]


# ----------------------------------------------------------------- model
class CRNN(nn.Module):
    def __init__(self, n_classes, hid=128):
        super().__init__()
        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
        self.cnn = nn.Sequential(
            *blk(1, 32), nn.MaxPool2d(2, 2),          # 24 x W/2
            *blk(32, 64), nn.MaxPool2d(2, 2),         # 12 x W/4
            *blk(64, 128), *blk(128, 128), nn.MaxPool2d((2, 1)),   # 6
            *blk(128, 192), nn.MaxPool2d((2, 1)),     # 3
        )
        self.rnn = nn.LSTM(192, hid, num_layers=2, bidirectional=True, dropout=0.25)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(2 * hid, n_classes)

    def forward(self, x):
        f = self.cnn(x).mean(2)            # B, C, W/4
        f = f.permute(2, 0, 1)             # T, B, C
        f, _ = self.rnn(f)
        return self.fc(self.drop(f)).log_softmax(-1)   # T, B, classes


# ----------------------------------------------------------------- metrics
def cer(preds, refs):
    e = sum(editdistance.eval(nfc(p), nfc(r)) for p, r in zip(preds, refs))
    return e / max(1, sum(len(nfc(r)) for r in refs))


def make_tok(segment):
    if segment:
        from khmernltk import word_tokenize
        return lambda s: [w for w in word_tokenize(s) if w.strip()]
    return lambda s: s.split()


def wer(preds, refs, tok):
    e = sum(editdistance.eval(tok(nfc(p)), tok(nfc(r))) for p, r in zip(preds, refs))
    return e / max(1, sum(len(tok(nfc(r))) for r in refs))


@torch.no_grad()
def predict(model, loader, vocab, dev):
    model.eval()
    preds, refs, idxs = [], [], []
    for xs, ys, in_len, y_len, texts, ids in loader:
        out = model(xs.to(dev)).argmax(-1).cpu().numpy()   # T, B
        for b in range(out.shape[1]):
            preds.append(vocab.decode_greedy(out[: in_len[b], b]))
        refs += texts; idxs += ids
    return preds, refs, idxs


# ----------------------------------------------------------------- train
def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = get_device(); print("device:", dev)
    tr, va = load_split(a.data, "train"), load_split(a.data, "val")
    vocab = Vocab.build(tr.text)
    print("vocab size (incl. blank):", len(vocab.itos))
    with open(os.path.join(a.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab.itos, f, ensure_ascii=False, indent=2)

    tl = DataLoader(
        LineDS(tr, vocab, train=True, aug=not a.no_aug, filter_ctc=True),
        batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=a.workers
    )
    vl = DataLoader(
        LineDS(va, vocab, train=False, aug=False, filter_ctc=False),
        batch_size=32, collate_fn=collate, num_workers=a.workers
    )

    model = CRNN(len(vocab.itos)).to(dev)
    print("params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                                steps_per_epoch=len(tl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best, bad, log = 9, 0, []

    for ep in range(1, a.epochs + 1):
        model.train(); tot, t0 = 0, time.time()
        for xs, ys, in_len, y_len, _, _ in tl:
            lp = model(xs.to(dev))
            loss = ctc(lp.cpu(), ys, in_len, y_len)   # CTC on CPU: safest across backends
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); tot += loss.item()
        p, r, _ = predict(model, vl, vocab, dev)
        v = cer(p, r)
        log.append({"epoch": ep, "train_loss": tot / len(tl), "val_cer": v})
        print(f"ep {ep:3d} loss {tot/len(tl):.3f} val CER {v:.4f} ({time.time()-t0:.0f}s)")
        if v < best:
            best, bad = v, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    with open(os.path.join(a.out, "log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"best val CER: {best:.4f}")


# ----------------------------------------------------------------- test
def test(a):
    dev = get_device()
    with open(os.path.join(a.out, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = Vocab(json.load(f)[1:])
    te = load_split(a.data, "test")
    dl = DataLoader(LineDS(te, vocab), batch_size=32, collate_fn=collate)
    model = CRNN(len(vocab.itos)).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
    p, r, idx = predict(model, dl, vocab, dev)
    te = te.iloc[idx].reset_index(drop=True)
    te["pred"] = p
    tok = make_tok(a.segment)

    res = {"CER": cer(p, r), "WER": wer(p, r, tok), "n": len(r)}
    for s in ["khmer", "latin", "mixed", "other"]:
        m = (te.script == s).values
        if m.any():
            res[f"CER_{s}"] = cer(te.pred[m].tolist(), te.text[m].tolist())
            res[f"n_{s}"] = int(m.sum())
    if "tier" in te.columns:
        m = (te.tier == "gold").values
        if m.any():
            res["CER_gold"] = cer(te.pred[m].tolist(), te.text[m].tolist())
    for lv in sorted(te.legibility.dropna().unique()):
        m = (te.legibility == lv).values
        res[f"CER_legibility_{lv}"] = cer(te.pred[m].tolist(), te.text[m].tolist())
    print(json.dumps(res, indent=2, ensure_ascii=False))
    with open(os.path.join(a.out, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    te["line_cer"] = [editdistance.eval(nfc(x), nfc(y)) / max(1, len(nfc(y)))
                      for x, y in zip(te.pred, te.text)]
    te.sort_values("line_cer", ascending=False)[
        ["file_name", "script", "legibility", "text", "pred", "line_cer"]
    ].to_csv(os.path.join(a.out, "test_errors.csv"), index=False, encoding="utf-8-sig")
    print("saved test_errors.csv (worst lines first) for error analysis")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["explore", "train", "test"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/crnn")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--segment", action="store_true", help="khmernltk word segmentation for WER")
    a = ap.parse_args()
    {"explore": explore, "train": train, "test": test}[a.cmd](a)