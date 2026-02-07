import torch
import torch.nn as nn
import torch.nn.functional as F


class TFEM(nn.Module):
    def __init__(self, channels= 64, reduction= 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.dw1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

        self.global_average_pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(channels // reduction, 4)
        self.FC = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.act(self.conv1(x))
        x1 = self.act(self.dw1(x1))
        x1 = self.dw2(x1)

        x_abs = torch.abs(x)
        gap = self.global_average_pool(x_abs).flatten(1)           # (B,C)
        alpha = self.FC(gap)                                       # (B,C)
        threshold = (gap * alpha).unsqueeze(-1).unsqueeze(-1)      # (B,C,1,1)
        x_shrink = torch.sign(x) * F.relu(x_abs - threshold)

        return x_shrink + x1

