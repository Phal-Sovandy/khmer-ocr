# Optional ablations

Not run by `scripts/run_experiments.py --ablations` (it only reads `configs/ablations/*.yaml`).
To run one, move it up into `configs/ablations/`, or run it directly:

    python scripts/train.py --config configs/ablations/optional/arch_dil_1235.yaml
    python -m training.pretrain_character --config configs/ablations/optional/pretrain_char_t02.yaml
    python scripts/train.py --config configs/ablations/finetune.yaml --name ft_char_t02 \
        --init-from experiments/ablations/pretrain/char_t02/encoder.pt
