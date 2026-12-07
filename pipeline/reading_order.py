import numpy as np


def reading_order(boxes, line_overlap=0.5):
    """Top-to-bottom line grouping by vertical overlap, left-to-right within a line.
    Returns (order, line_ids), both aligned: order[k] is the index of the k-th box to read.
    Limitation: single-column logic; multi-column layouts need a layout-analysis step."""
    if len(boxes) == 0:
        return [], []
    bb = np.array([[np.min(np.asarray(b)[:, 0]), np.min(np.asarray(b)[:, 1]),
                    np.max(np.asarray(b)[:, 0]), np.max(np.asarray(b)[:, 1])] for b in boxes], float)
    lines = []
    for i in np.argsort((bb[:, 1] + bb[:, 3]) / 2):
        y0, y1 = bb[i, 1], bb[i, 3]
        best, best_r = None, 0.0
        for L in lines:
            ov = min(y1, L["y1"]) - max(y0, L["y0"])
            r = ov / max(1e-6, min(y1 - y0, L["y1"] - L["y0"]))
            if r > best_r:
                best, best_r = L, r
        if best is not None and best_r >= line_overlap:
            best["m"].append(int(i))
            best["y0"] = min(best["y0"], y0)
            best["y1"] = max(best["y1"], y1)
        else:
            lines.append({"y0": y0, "y1": y1, "m": [int(i)]})
    lines.sort(key=lambda L: (L["y0"] + L["y1"]) / 2)
    order, ids = [], []
    for li, L in enumerate(lines):
        for i in sorted(L["m"], key=lambda k: bb[k, 0]):
            order.append(i)
            ids.append(li)
    return order, ids


def join_text(texts, line_ids):
    """Lines separated by newline, boxes on one line by a space."""
    out, prev = [], None
    for t, l in zip(texts, line_ids):
        if prev is not None:
            out.append("\n" if l != prev else " ")
        out.append(t)
        prev = l
    return "".join(out)
