# vision.py — 从零训练的 32x32 视觉编码器（ResNet-18 风格）+ 视觉投影器
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import IMG_CLASSES, VISION_DIM, VISION_TOKENS, DIM


class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.short = None
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c))

    def forward(self, x):
        idt = x if self.short is None else self.short(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + idt)


class VisionEncoder(nn.Module):
    """CIFAR-100 32x32 输入的 ResNet-18 风格编码器，输出 4x4 特征图。"""
    def __init__(self, num_classes=IMG_CLASSES, widths=(64, 128, 256, 512)):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c1), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(BasicBlock(c1, c1), BasicBlock(c1, c1))        # 32x32
        self.layer2 = nn.Sequential(BasicBlock(c1, c2, 2), BasicBlock(c2, c2))     # 16x16
        self.layer3 = nn.Sequential(BasicBlock(c2, c3, 2), BasicBlock(c3, c3))     # 8x8
        self.layer4 = nn.Sequential(BasicBlock(c3, c4, 2), BasicBlock(c4, c4))     # 4x4
        self.out_dim = c4
        self.classifier = nn.Linear(c4, num_classes)

    def features(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(self, x):
        fmap = self.features(x)           # (B, 512, 4, 4)
        feat = fmap.mean(dim=(2, 3))      # (B, 512)
        logits = self.classifier(feat)
        return logits, feat, fmap


class VisionProjector(nn.Module):
    """把视觉特征图映射为 n_tokens 个与 LLM 同维度的软 token。"""
    def __init__(self, vision_dim=VISION_DIM, grid=2, out_dim=DIM,
                 n_tokens=VISION_TOKENS):
        super().__init__()
        self.grid = grid
        self.n_tokens = n_tokens
        self.out_dim = out_dim
        self.proj = nn.Linear(vision_dim * grid * grid, out_dim * n_tokens)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, fmap):
        x = F.adaptive_avg_pool2d(fmap, (self.grid, self.grid)).flatten(1)
        x = self.proj(x).view(-1, self.n_tokens, self.out_dim)
        return self.norm(x)
