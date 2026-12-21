import csv
import json
import os
import unicodedata

_STRIP = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)
COENG = "\u17d2"


def normalize(text: str) -> str:
    """NFC, drop zero-width chars, collapse whitespace. Used for labels AND metrics."""
    text = unicodedata.normalize("NFC", text).translate(_STRIP)
    return " ".join(text.split())


def _is_base(ch):   # Khmer consonants + independent vowels
    return 0x1780 <= ord(ch) <= 0x17B3


def _is_mark(ch):   # dependent vowels, signs, diacritics
    o = ord(ch)
    return 0x17B4 <= o <= 0x17D3 or o == 0x17DD


def split_graphemes(text: str):
    """Khmer orthographic clusters: base + (COENG + consonant)* + vowels/signs.
    Non-Khmer characters (space, digits, latin, punctuation) are single units."""
    out, prev_coeng = [], False
    for ch in text:
        if out and (prev_coeng or (_is_mark(ch) and _is_base(out[-1][0]))):
            out[-1] += ch
        else:
            out.append(ch)
        prev_coeng = ch == COENG
    return out


def tokenize(text: str, unit: str):
    return split_graphemes(text) if unit == "grapheme" else list(text)


class Vocab:
    """Index 0 is the CTC blank. Built from TRAIN labels only."""
    def __init__(self, units, unit):
        self.unit = unit
        self.itos = ["<blank>"] + list(units)
        self.stoi = {u: i for i, u in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, unit):
        units = sorted({u for t in texts for u in tokenize(t, unit)})
        return cls(units, unit)

    def __len__(self):
        return len(self.itos)

    def encode(self, text, strict=False):
        ids = []
        for u in tokenize(text, self.unit):
            if u in self.stoi:
                ids.append(self.stoi[u])
            elif strict:
                raise KeyError(f"unit not in vocab: {u!r}")
        return ids

    def decode_greedy(self, ids):
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.itos[i])
            prev = i
        return "".join(out)

    def save(self, path):
        json.dump({"unit": self.unit, "units": self.itos[1:]},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        return cls(d["units"], d["unit"])


def read_list(path, image_prefix=None, root=None):
    rows = []
    if path.lower().endswith(".csv"):
        if root and not os.path.isabs(path):
            path = os.path.join(root, path)
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {"file_name", "text"}.issubset(reader.fieldnames):
                raise ValueError(f"{path} must have file_name and text columns")
            prefix = image_prefix or os.path.basename(os.path.dirname(path))
            for row in reader:
                rows.append((os.path.join(prefix, row["file_name"]), normalize(row["text"])))
        return rows

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            p, t = line.split("\t", 1)
            rows.append((p, normalize(t)))
    return rows


def check_split_leakage(check_text=True, **splits):
    """Raise if image paths, or optionally normalized text lines, overlap splits."""
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = splits[names[i]], splits[names[j]]
            t = {x[1] for x in a} & {x[1] for x in b} if check_text else set()
            p = {x[0] for x in a} & {x[0] for x in b}
            if t or p:
                raise ValueError(f"Leakage {names[i]}/{names[j]}: "
                                 f"{len(t)} shared texts, {len(p)} shared images")
