import torch
import torch.nn as nn


class ElementScale(nn.Module):
    def __init__(self, embed_dims: int, init_value: float = 1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1, embed_dims, 1, 1) * init_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class MultiOrderDWConv(nn.Module):
    def __init__(self, embed_dims: int, channel_split=(1, 3, 4)):
        super().__init__()
        assert len(channel_split) == 3, "channel_split 必须长度为 3"
        assert embed_dims % sum(channel_split) == 0, "embed_dims 必须能被 sum(channel_split) 整除"

        split_ratio = [i / sum(channel_split) for i in channel_split]
        self.embed_dims = embed_dims
        self.embed_dims_1 = int(embed_dims * split_ratio[1])
        self.embed_dims_2 = int(embed_dims * split_ratio[2])
        self.embed_dims_0 = embed_dims - self.embed_dims_1 - self.embed_dims_2

        self.dwconv0 = nn.Conv2d(
            embed_dims, embed_dims,
            kernel_size=3, padding=1,
            groups=embed_dims, dilation=1, bias=False
        )

        self.dwconv1 = nn.Conv2d(
            self.embed_dims_1, self.embed_dims_1,
            kernel_size=3, padding=1,
            groups=self.embed_dims_1, dilation=1, bias=False
        )

        self.dwconv2 = nn.Conv2d(
            self.embed_dims_2, self.embed_dims_2,
            kernel_size=5, padding=4,
            groups=self.embed_dims_2, dilation=2, bias=False
        )

        self.pwconv = nn.Conv2d(embed_dims, embed_dims, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dwconv0(x)

        x_0 = x[:, :self.embed_dims_0, ...]
        x_1 = x[:, self.embed_dims_0:self.embed_dims_0 + self.embed_dims_1, ...]
        x_2 = x[:, self.embed_dims - self.embed_dims_2:, ...]

        x_1 = self.dwconv1(x_1)
        x_2 = self.dwconv2(x_2)

        x = torch.cat([x_0, x_1, x_2], dim=1)
        x = self.pwconv(x)
        return x


class BFEM(nn.Module):

    def __init__(self,
                 embed_dims: int,
                 attn_dw_dilation=(1, 2, 3),
                 attn_channel_split=(1, 3, 4),
                 attn_act_fuc=nn.SiLU,
                 sigma_init: float = 1e-5):
        super().__init__()

        self.proj1 = nn.Conv2d(embed_dims, embed_dims, kernel_size=1, bias=False)
        self.gate  = nn.Conv2d(embed_dims, embed_dims, kernel_size=1, bias=False)

        self.value = MultiOrderDWConv(
            embed_dims,
            channel_split=attn_channel_split
        )

        self.proj2 = nn.Conv2d(embed_dims, embed_dims, kernel_size=1, bias=False)

        self.gate_act  = attn_act_fuc()
        self.value_act = attn_act_fuc()
        self.act       = attn_act_fuc()

        self.sigma = ElementScale(embed_dims, sigma_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.proj1(x)
        mean_hw = x.mean(dim=(2, 3), keepdim=True)

        x = self.sigma(x - mean_hw) + x
        x = self.act(x)

        x = self.gate_act(self.gate(x)) * self.value_act(self.value(x))

        x = self.proj2(x)
        x = x + shortcut
        return x
