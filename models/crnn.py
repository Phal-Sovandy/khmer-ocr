"""CRNN: VGG-style CNN + 2-layer BiLSTM + CTC (teammate model, branch `crnn`, araeht).

Input (B, 3, 32, W) from our preprocessing -> CTC logits (B, W/4, num_classes), like SVTR.
The CNN reduces the height 32 -> 1 (four poolings of 2, then a (2,1) conv), so data.img_h must be 32.
"""
import torch.nn as nn


class CRNNRecognizer(nn.Module):
    def __init__(self, num_classes, hidden_size=256, img_h=32):
        super().__init__()
        if img_h != 32:
            raise ValueError(f"CRNN needs data.img_h = 32 (got {img_h}): its CNN reduces height 32 to 1")
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (2, 1)), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):
        features = self.cnn(images).squeeze(2).transpose(1, 2)     # (B, W/4, 512)
        sequence, _ = self.rnn(features)
        return self.classifier(sequence)
