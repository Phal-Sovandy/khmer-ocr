"""CNN + BiLSTM + CTC (teammate model, branch `feature/cnn-bilstm-ctc`, CPS168; ported from their notebook).

CNN (conv-BN-ReLU blocks) -> flatten channels x remaining height -> linear projection -> 2-layer BiLSTM -> CTC.
Input (B, 3, H, W) from our preprocessing, converted to grayscale as in the original -> logits (B, W/4, classes).
Default height 64 (H/16 = 4 rows are flattened into the projection), so data.img_h must be a multiple of 16.
"""
import torch.nn as nn


def conv_bn(i, o, k=3, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CNNBiLSTMRecognizer(nn.Module):
    def __init__(self, num_classes, img_h=64, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        if img_h % 16:
            raise ValueError(f"cnn_bilstm needs data.img_h divisible by 16 (got {img_h})")
        self.cnn = nn.Sequential(
            conv_bn(1, 64), nn.MaxPool2d(2, 2),                                       # H/2  x W/2
            conv_bn(64, 128), nn.MaxPool2d(2, 2),                                     # H/4  x W/4
            conv_bn(128, 256), conv_bn(256, 256), nn.MaxPool2d((2, 1), (2, 1)),       # H/8  x W/4
            conv_bn(256, 384), conv_bn(384, 384), nn.MaxPool2d((2, 1), (2, 1)),       # H/16 x W/4
            nn.Dropout2d(0.1),
        )
        self.proj = nn.Sequential(nn.Linear(384 * (img_h // 16), hidden), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        x = x.mean(1, keepdim=True)                     # RGB -> grayscale (same [-1, 1] range)
        f = self.cnn(x)                                 # B x C x H' x W'
        B, C, H, W = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, W, C * H)  # B x W' x (C*H')
        f, _ = self.rnn(self.proj(f))
        return self.fc(self.drop(f))                    # B x W' x classes
