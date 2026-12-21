```
pip install transformers datasets accelerate regex pyyaml pillow
python vat/train_trocr.py --config configs/trocr_hf.yaml      # add --resume to continue
python vat/evaluate_trocr.py --config configs/trocr_hf.yaml --split val
python vat/evaluate_trocr.py --config configs/trocr_hf.yaml --split test   # once, at the end
```