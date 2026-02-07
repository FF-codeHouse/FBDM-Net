import torch
import torch.nn as nn
import torch.nn.functional as F


class DFBM(nn.Module):

    def __init__(self, in_channels=64, reduction=4, min_channels=16):
        super(DFBM, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        mid_channels = max(in_channels // reduction, min_channels)

        # 1. 特征嵌入层 - 将T和B映射到与F相同的通道空间
        self.target_embed = nn.Sequential(
            nn.Conv2d(64, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1, bias=False)
        )

        self.background_embed = nn.Sequential(
            nn.Conv2d(64, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1, bias=False)
        )

        self.scene_analyzer = nn.Sequential(
            # 移除AdaptiveAvgPool2d和Flatten！
            nn.Linear(in_channels * 3, mid_channels * 4),  # 192 → 64
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels * 4, mid_channels),  # 64 → 16
            nn.ReLU(inplace=True)
        )
        # 3. 自适应权重生成器
        # 生成三个权重: 目标增强系数, 背景抑制系数, 保留系数
        self.weight_generator = nn.Sequential(
            nn.Linear(mid_channels, mid_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels // 2, 3),  # [α_target, β_background, γ_retain]
            nn.Sigmoid()  # 输出在[0,1]范围内
        )

        # 4. 空间注意力模块 - 生成精细的空间调制图
        self.target_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1),
            nn.Sigmoid()  # 输出目标注意力图
        )

        self.background_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1),
            nn.Sigmoid()  # 输出背景注意力图
        )

        self.feature_refiner = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, 1),
            nn.BatchNorm2d(in_channels)
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, F, T, B):
        B_, C, H, W = F.shape

        # === 1. 特征嵌入 ===
        T_embed = self.target_embed(T)  # [B, C, H, W]
        B_embed = self.background_embed(B)  # [B, C, H, W]


        # 提取全局特征
        gF = F.mean(dim=[2, 3], keepdim=True)  # [B, C, 1, 1]
        gT = T_embed.mean(dim=[2, 3], keepdim=True)  # [B, C, 1, 1]
        gB = B_embed.mean(dim=[2, 3], keepdim=True)  # [B, C, 1, 1]

        scene_features = torch.cat([gF, gT, gB], dim=1).squeeze(-1).squeeze(-1)  # [B, 3C]
        scene_context = self.scene_analyzer(scene_features)

        alpha, beta, gamma = self.weight_generator(scene_context).chunk(3, dim=1)

        alpha = alpha.view(B_, 1, 1, 1)  # [B, 1, 1, 1]
        beta = beta.view(B_, 1, 1, 1)  # [B, 1, 1, 1]
        gamma = gamma.view(B_, 1, 1, 1)  # [B, 1, 1, 1]


        target_input = torch.cat([F, T_embed], dim=1)  # [B, 2C, H, W]
        A_target = self.target_attention(target_input)  # [B, C, H, W]

        background_input = torch.cat([F, B_embed], dim=1)  # [B, 2C, H, W]
        A_background = self.background_attention(background_input)  # [B, C, H, W]

        F_target_enhanced = F * (1.0 + alpha * A_target)

        # 背景抑制部分
        F_background_suppressed = F * (1.0 - beta * A_background)

        # 平衡调制
        F_modulated = gamma * F_target_enhanced + (1.0 - gamma) * F_background_suppressed

        return F_modulated
