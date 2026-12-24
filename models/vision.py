# TomaLite-YOLO | vision release, 2026-12-24 | GPL-3.0 | see NOTICE.md
"""Tomato detection modules. EMA here denotes efficient multi-scale attention."""
import torch
from torch import nn

from models.common import C3, Conv


class EfficientAttention(nn.Module):
    """Grouped axial pooling and cross-spatial attention (Ouyang et al., 2023)."""
    def __init__(self, channels, groups=16):
        super().__init__()
        if groups <= 0 or channels % groups:
            raise ValueError("EMA requires channels divisible by groups")
        self.groups = groups
        width = channels // groups
        self.axial = nn.Conv2d(width, width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(width, width)

    @staticmethod
    def interaction(query, values):
        weights = query.mean((2, 3)).softmax(1).unsqueeze(1)
        return torch.bmm(weights, values.flatten(2))

    def forward(self, x):
        b, c, h, w = x.shape
        features = x.reshape(b * self.groups, c // self.groups, h, w)
        pooled_h = features.mean(3, keepdim=True)
        pooled_w = features.mean(2, keepdim=True).transpose(2, 3)
        gates = self.axial(torch.cat((pooled_h, pooled_w), dim=2)).sigmoid()
        gh, gw = gates.split((h, w), dim=2)
        axial = self.norm(features * gh * gw.transpose(2, 3))
        local = self.local(features)
        scores = self.interaction(axial, local) + self.interaction(local, axial)
        mask = scores.reshape(b * self.groups, 1, h, w).sigmoid()
        return (features * mask).reshape_as(x)


class C3EMA(C3):
    """Keep the original C3 keys so pretrained backbone tensors still match."""
    def __init__(self, c1, c2, n=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut)
        self.attention = EfficientAttention(c2)

    def forward(self, x):
        return self.attention(super().forward(x))


class BiFPNNode(nn.Module):
    """Fast normalized weighted sum followed by a separable convolution."""
    def __init__(self, channels, inputs):
        super().__init__()
        # train.py registers these scalars in the no-weight-decay parameter group.
        self.weight = nn.Parameter(torch.ones(inputs))
        self.refine = nn.Sequential(
            Conv(channels, channels, k=3, g=channels, act=False),
            Conv(channels, channels, k=1),
        )

    def forward(self, inputs):
        if len(inputs) != self.weight.numel():
            raise ValueError("Expected one coefficient per input")
        w = self.weight.relu()
        w = (w / (w.sum() + 1e-4)).to(inputs[0].dtype)
        return self.refine(sum(t * k for t, k in zip(inputs, w.unbind())))
