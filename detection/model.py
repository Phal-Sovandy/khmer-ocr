"""DBNet++ (Liao et al., TPAMI 2022): ResNet backbone -> FPN -> Adaptive Scale Fusion -> DB head.
Deviation from the paper: no deformable convolutions in the backbone."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CH = {"resnet18": [64, 128, 256, 512], "resnet34": [64, 128, 256, 512],
      "resnet50": [256, 512, 1024, 2048]}


class ResNetBackbone(nn.Module):
    def __init__(self, name="resnet18", pretrained=True):
        super().__init__()
        m = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.out_channels = CH[name]

    def forward(self, x):
        c2 = self.l1(self.stem(x))   # 1/4
        c3 = self.l2(c2)             # 1/8
        c4 = self.l3(c3)             # 1/16
        c5 = self.l4(c4)             # 1/32
        return [c2, c3, c4, c5]


class ASF(nn.Module):
    """Adaptive Scale Fusion: spatial attention then per-scale channel weights."""
    def __init__(self, in_ch, inter, n):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, inter, 3, padding=1)
        self.spatial = nn.Sequential(nn.Conv2d(1, 1, 3, padding=1, bias=False), nn.ReLU(True),
                                     nn.Conv2d(1, 1, 1, bias=False), nn.Sigmoid())
        self.channel = nn.Sequential(nn.Conv2d(inter, n, 1, bias=False), nn.Sigmoid())

    def forward(self, fuse, feats):
        f = self.conv(fuse)
        a = self.spatial(f.mean(1, keepdim=True)) + f
        a = self.channel(a)                                   # (B, n, H, W)
        return torch.cat([a[:, i:i + 1] * feats[i] for i in range(len(feats))], 1)


class Neck(nn.Module):
    def __init__(self, in_chs, inner=256, use_asf=True):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, inner, 1, bias=False) for c in in_chs])
        self.smooth = nn.ModuleList([nn.Conv2d(inner, inner // 4, 3, padding=1, bias=False)
                                     for _ in in_chs])
        self.asf = ASF(inner, inner // 4, len(in_chs)) if use_asf else None
        self.out_channels = inner

    def forward(self, feats):
        c2, c3, c4, c5 = feats
        up = lambda x, ref: F.interpolate(x, size=ref.shape[2:], mode="nearest")
        p5 = self.lat[3](c5)
        p4 = self.lat[2](c4) + up(p5, c4)
        p3 = self.lat[1](c3) + up(p4, c3)
        p2 = self.lat[0](c2) + up(p3, c2)
        outs = [self.smooth[0](p2)] + [up(self.smooth[i](p), c2)
                                       for i, p in zip((1, 2, 3), (p3, p4, p5))]
        fuse = torch.cat(outs, 1)
        return self.asf(fuse, outs) if self.asf is not None else fuse


def _branch(in_ch):
    mid = in_ch // 4
    return nn.Sequential(
        nn.Conv2d(in_ch, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(True),
        nn.ConvTranspose2d(mid, mid, 2, 2), nn.BatchNorm2d(mid), nn.ReLU(True),
        nn.ConvTranspose2d(mid, 1, 2, 2))                      # logits at full resolution


class DBHead(nn.Module):
    def __init__(self, in_ch, k=50):
        super().__init__()
        self.binarize, self.thresh, self.k = _branch(in_ch), _branch(in_ch), k

    def forward(self, x):
        p = torch.sigmoid(self.binarize(x).float())
        if not self.training:
            return {"prob": p}
        t = torch.sigmoid(self.thresh(x).float())
        b = torch.reciprocal(1 + torch.exp(-self.k * (p - t)))   # differentiable binarization
        return {"prob": p, "thresh": t, "binary": b}


class DBNetPP(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, inner=256, use_asf=True, k=50):
        super().__init__()
        self.backbone = ResNetBackbone(backbone, pretrained)
        self.neck = Neck(self.backbone.out_channels, inner, use_asf)
        self.head = DBHead(inner, k)

    def forward(self, x):
        return self.head(self.neck(self.backbone(x)))


def build_detector(mcfg, pretrained=None):
    return DBNetPP(mcfg["backbone"], mcfg["pretrained"] if pretrained is None else pretrained,
                   mcfg["inner"], mcfg["use_asf"], mcfg["k"])
