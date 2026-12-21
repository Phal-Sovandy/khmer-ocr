"""ResNet-18 + BiLSTM + CTC (teammate model, branch `feature/khmer-ocr-resnet18-ctc`, Hangcheavchhi).

RECONSTRUCTED from the method section of their README: the branch only contains an older script without the
ResNet code. Check it against their real code before reporting results. README description:
    "ResNet-18 stem + layer1-3 (ImageNet weights, grayscale first layer, stride (2,1) in layer2/3 so the number
     of time steps is width/4) -> 2-layer BiLSTM (128 hidden) -> Linear -> CTC. 3.6M parameters."
    Dropout 0.25; learning rate 2e-3 for the head and 5e-4 for the backbone (model.backbone_lr here).
The height left after layer3 (H/16) is averaged, as in their small-CNN model. This gives 3.6M parameters.

Input (B, 3, H, W) from our preprocessing -> grayscale -> logits (B, W/4, classes). Default height 64.
"""
import torch.nn as nn


class ResNetCRNNRecognizer(nn.Module):
    def __init__(self, num_classes, hidden=128, dropout=0.25, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        conv1.weight.data = r.conv1.weight.data.sum(1, keepdim=True)     # grayscale first layer
        for layer in (r.layer2, r.layer3):                               # stride (2,1): width stays W/4
            layer[0].conv1.stride = (2, 1)
            layer[0].downsample[0].stride = (2, 1)
        self.backbone = nn.Sequential(conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        f = self.backbone(x.mean(1, keepdim=True)).mean(2)   # B x 256 x W/4 (height averaged)
        f, _ = self.rnn(f.permute(2, 0, 1))                  # T x B x 2*hidden
        return self.fc(self.drop(f)).transpose(0, 1)         # B x T x classes

    def param_groups(self, lr, backbone_lr):
        """Pretrained backbone gets its own (lower) learning rate, as in the original.
        The head group must stay first: the Trainer logs param_groups[0]'s learning rate."""
        head = [p for n, p in self.named_parameters() if not n.startswith("backbone.")]
        return [{"params": head, "lr": lr}, {"params": self.backbone.parameters(), "lr": backbone_lr}]
