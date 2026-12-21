"""Load-time combination of line datasets (khmer_data/line_sources.py), on tiny fake sources.

    python tests/test_line_sources.py
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from datasets import Dataset, DatasetDict, Image as HFImage

from khmer_data.line_sources import load_lines


def img(path, w=60):
    Image.new("RGB", (w, 20), (255, 255, 255)).save(path)


def make(tmp):
    # 1) hf_splits source (like data/built/khmer_lines_v1/splits)
    p = os.path.join(tmp, "a.png")
    img(p)
    def ds(texts):
        return Dataset.from_dict({"image": [p] * len(texts), "text": texts,
                                  "source": ["hf/x"] * len(texts)}).cast_column("image", HFImage())
    DatasetDict({"train": ds(["ក", "ខ", "SHARED", "ពីរ​"]), "val": ds(["គ"]),
                 "test": ds(["ឃ"])}).save_to_disk(os.path.join(tmp, "hf"))
    # 2) split_folders source (like the gold set); its test contains "SHARED" -> must leave hf train
    for split, rows in {"train": [("t1.png", "ង")], "val": [("v1.png", "ច")],
                        "test": [("x1.png", "SHARED"), ("x2.png", "ឆ"), ("gone.png", "ជ")]}.items():
        d = os.path.join(tmp, "gold", split)
        os.makedirs(d)
        with open(os.path.join(d, "metadata.csv"), "w", encoding="utf-8") as f:
            f.write("file_name,text,script\n")
            for fn, t in rows:
                if fn != "gone.png":                 # missing image -> dropped
                    img(os.path.join(d, fn))
                f.write(f"{fn},{t},khmer\n")
    # 3) csv source without splits; crops of a page share the prefix before _NNNN
    d = os.path.join(tmp, "lay", "crops")
    os.makedirs(d)
    with open(os.path.join(tmp, "lay", "labels.csv"), "w", encoding="utf-8") as f:
        f.write("file_name,text\n")
        for page in range(30):
            for k in range(3):
                fn = f"page ({page})_{k:04d}.jpg"
                img(os.path.join(d, fn))
                f.write(f"{fn},ទំព័រ{page}_{k}\n")
        f.write(f"long_0000.jpg,{'ក' * 300}\n")      # longer than img_w // 4 -> dropped
    img(os.path.join(d, "long_0000.jpg"))
    return {"version": "test", "sources": [
        {"name": "hf_v1", "type": "hf_splits", "path": os.path.join(tmp, "hf")},
        {"name": "gold", "type": "split_folders", "path": os.path.join(tmp, "gold")},
        {"name": "lay", "type": "csv", "path": os.path.join(tmp, "lay"), "csv": "labels.csv",
         "image_dir": "crops", "group_regex": r"^(.*)_\d+\.\w+$", "split": {"val": 0.2, "test": 0.2}}]}


def main():
    tmp = tempfile.mkdtemp(prefix="khmer_lines_test_")
    try:
        recipe = make(tmp)
        dd, rep = load_lines({"lines": recipe, "img_w": 800}, return_report=True)
        assert set(dd) == {"train", "val", "test"}
        assert dd["train"].column_names == ["image", "text", "source"], dd["train"].column_names
        tr = set(dd["train"]["text"])
        assert "SHARED" not in tr and "SHARED" in dd["test"]["text"], "cross-source leakage not removed"
        assert "ពីរ" in tr, "text not normalized (zero-width space)"
        assert rep["dropped"]["missing_image"] == 1 and rep["dropped"]["label_too_long"] == 1, rep["dropped"]
        assert rep["dropped"]["train_text_in_val_or_test"] == 1
        # pages never split across train/val/test
        where = {}
        for k in dd:
            for s, t in zip(dd[k]["source"], dd[k]["text"]):
                if s == "lay":
                    where.setdefault(t.split("_")[0], set()).add(k)
        assert all(len(v) == 1 for v in where.values()), "a page landed in two splits"
        assert len({next(iter(v)) for v in where.values()}) == 3, "expected pages in all three splits"
        # deterministic
        _, rep2 = load_lines({"lines": recipe, "img_w": 800}, return_report=True, verbose=False)
        assert rep2["fingerprint"] == rep["fingerprint"]
        assert dd["test"][0]["image"].size == (60, 20)
        print(rep["per_split"], rep["per_source_per_split"])
        print("ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
