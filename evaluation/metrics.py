from khmer_data.preprocessing import normalize, tokenize


def edit_distance(a, b):
    """Levenshtein distance"""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def compute_metrics(preds, refs, unit="grapheme"):
    """CER over `unit` (frozen, same as vocab unit). WER over whitespace tokens.
    NOTE: Khmer has no word spaces; WER is only meaningful if refs are space-delimited
    or you plug in a word segmenter here (keep it identical across experiments)."""
    preds = [normalize(p) for p in preds]
    refs = [normalize(r) for r in refs]
    ce = cl = we = wl = exact = 0
    for p, r in zip(preds, refs):
        pu, ru = tokenize(p, unit), tokenize(r, unit)
        ce += edit_distance(pu, ru)
        cl += max(1, len(ru))
        pw, rw = p.split(), r.split()
        we += edit_distance(pw, rw)
        wl += max(1, len(rw))
        exact += p == r
    n = max(1, len(refs))
    return {"cer": ce / cl, "wer": we / wl, "exact_acc": exact / n}
