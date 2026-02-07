#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import torch
import torch.nn as nn

# from .darknet import BaseConv, CSPDarknet, CSPLayer, DWConv
from nets.darknet import BaseConv, CSPDarknet, CSPLayer, DWConv
import torch.nn.functional as F
from nets.DFBM import DFBM
from nets.BFEM import BFEM
from nets.TFEM import TFEM

class Head(nn.Module):
    def __init__(self, num_classes, width=1.0, in_channels=[256], act="silu", depthwise=False, ):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(in_channels=int(in_channels[i] * width), out_channels=int(256 * width), ksize=1, stride=1,
                         act=act))
            self.cls_convs.append(nn.Sequential(*[
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
            ]))
            self.cls_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=num_classes, kernel_size=1, stride=1, padding=0)
            )

            self.reg_convs.append(nn.Sequential(*[
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act)
            ]))
            self.reg_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=4, kernel_size=1, stride=1, padding=0)
            )
            self.obj_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=1, kernel_size=1, stride=1, padding=0)
            )

    def forward(self, inputs):
        # ---------------------------------------------------#
        #   inputs输入
        #   P3_out  80, 80, 256
        #   P4_out  40, 40, 512
        #   P5_out  20, 20, 1024
        # ---------------------------------------------------#
        outputs = []
        for k, x in enumerate(inputs):
            # ---------------------------------------------------#
            #   利用1x1卷积进行通道整合
            # ---------------------------------------------------#
            x = self.stems[k](x)
            # ---------------------------------------------------#
            #   利用两个卷积标准化激活函数来进行特征提取
            # ---------------------------------------------------#
            cls_feat = self.cls_convs[k](x)
            # ---------------------------------------------------#
            #   判断特征点所属的种类
            #   80, 80, num_classes
            #   40, 40, num_classes
            #   20, 20, num_classes
            # ---------------------------------------------------#
            cls_output = self.cls_preds[k](cls_feat)

            # ---------------------------------------------------#
            #   利用两个卷积标准化激活函数来进行特征提取
            # ---------------------------------------------------#
            reg_feat = self.reg_convs[k](x)
            # ---------------------------------------------------#
            #   特征点的回归系数
            #   reg_pred 80, 80, 4
            #   reg_pred 40, 40, 4
            #   reg_pred 20, 20, 4
            # ---------------------------------------------------#
            reg_output = self.reg_preds[k](reg_feat)
            # ---------------------------------------------------#
            #   判断特征点是否有对应的物体
            #   obj_pred 80, 80, 1
            #   obj_pred 40, 40, 1
            #   obj_pred 20, 20, 1
            # ---------------------------------------------------#
            obj_output = self.obj_preds[k](reg_feat)

            output = torch.cat([reg_output, obj_output, cls_output], 1)
            outputs.append(output)
        return outputs


class DecompositionModule9(nn.Module):
    def __init__(self, slayers=6, llayers=3, mlayers=3, channel=64):
        super(DecompositionModule9, self).__init__()
        self.lowrank = LowrankModule_BFEM()
        self.sparse = SparseModule_TFEM()
        self.merge = MergeModule9(channel=channel, layers=mlayers)


    def forward(self, D, T):

        B = self.lowrank(D, T)
        T = self.sparse(D, B, T)
        D = self.merge(B, T)
        return D, T,B

class LowrankModule_BFEM(nn.Module):
    def __init__(self, embed_dims=64, num_blocks=1, residual_scale=0.3):
        super().__init__()
        self.residual_scale = residual_scale
        self.f = nn.Sequential(*[
            BFEM(embed_dims) for _ in range(num_blocks)
        ])

    def forward(self, D, T):
        x = D - T
        B = x + self.residual_scale * self.f(x)
        return B

class SparseModule_TFEM(nn.Module):
    """
    循环 3 次更新：
      x0 = T + D - B
      Tk+1 = xk - eps * main(xk)
      xk+1 = Tk+1 + D - B   （等价于把 T 回代到 x）
    """
    def __init__(self, channels= 64, reduction= 32, eps_init= 0.01, num_blocks=1):
        super().__init__()
        self.main = TFEM(channels=channels, reduction=reduction)
        self.epsilon = nn.Parameter(torch.tensor([eps_init], dtype=torch.float32), requires_grad=True)
        self.num_blocks = num_blocks

    def forward(self, D: torch.Tensor, B: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        for _ in range(self.num_blocks):
            x = T + D - B
            T = x - self.epsilon * self.main(x)
        return T


class MergeModule9(nn.Module):
    def __init__(self, channel=64, layers=3):
        super(MergeModule9, self).__init__()
        convs = [nn.Conv2d(64, channel, kernel_size=3, padding=1, stride=1),
                 nn.BatchNorm2d(channel),
                 nn.ReLU(True)]
        for i in range(layers):
            convs.append(nn.Conv2d(channel, channel, kernel_size=3, padding=1, stride=1))
            convs.append(nn.BatchNorm2d(channel))
            convs.append(nn.ReLU(True))
        convs.append(nn.Conv2d(channel, 64, kernel_size=3, padding=1, stride=1))
        self.mapping = nn.Sequential(*convs)

    def forward(self, B, T):
        x = B + T
        D = self.mapping(x)
        return D



class PAFPN(nn.Module):
    def __init__(self, depth=1.0, width=1.0, in_features=("dark3", "dark4", "dark5"), in_channels=[256, 512, 1024],
                 depthwise=False, act="silu"):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        self.in_features = in_features

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # -------------------------------------------#
        #   20, 20, 1024 -> 20, 20, 512
        # -------------------------------------------#
        self.lateral_conv0 = BaseConv(int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act)

        # -------------------------------------------#
        #   40, 40, 1024 -> 40, 40, 512
        # -------------------------------------------#
        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # -------------------------------------------#
        #   40, 40, 512 -> 40, 40, 256
        # -------------------------------------------#
        self.reduce_conv1 = BaseConv(int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act)
        # -------------------------------------------#
        #   80, 80, 512 -> 80, 80, 256
        # -------------------------------------------#
        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # -------------------------------------------#
        #   80, 80, 256 -> 40, 40, 256
        # -------------------------------------------#
        self.bu_conv2 = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)
        # -------------------------------------------#
        #   40, 40, 256 -> 40, 40, 512
        # -------------------------------------------#
        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )
        self.conv_d = nn.Conv2d(in_channels=64, out_channels=1, kernel_size=1, stride=1, padding=0)
        self.conv_t = nn.Conv2d(in_channels=64, out_channels=1, kernel_size=1, stride=1, padding=0)
        # -------------------------------------------#
        #   40, 40, 512 -> 20, 20, 512
        # -------------------------------------------#
        self.bu_conv1 = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)
        # -------------------------------------------#
        #   20, 20, 1024 -> 20, 20, 1024
        # -------------------------------------------#
        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )
        self.DFBM=DFBM()
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.decos = nn.ModuleList()
        self.stage_num = 4
        for _ in range(4):
            self.decos.append(DecompositionModule9(4, 3,
                                                   3, 64))
        for m in self.modules():
            # 也可以判断是否为conv2d，使用相应的初始化方式
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    #     # 钩子容器，用来存储每个阶段的输出
    #     self.hooks = []
    # def save_output(self, name, output_dict):
    #         # 保存钩子输出
    #     if not hasattr(self, "hook_outputs"):
    #         self.hook_outputs = {}
    #     self.hook_outputs[name] = output_dict
    #
    # def register_hooks(self):
    #         # 注册钩子到每个DecompositionModule9模块
    #     for i, deco in enumerate(self.decos):
    #         deco_hook = deco.register_forward_hook(self.hook_fn(i))
    #         self.hooks.append(deco_hook)
    #
    # def hook_fn(self, stage_idx):
    #     def hook(module, input, output):
    #         # 获取D, T, B的输出，并保存
    #         D, T,B= output
    #         self.save_output(f"stage_{stage_idx}_D", D)
    #         self.save_output(f"stage_{stage_idx}_T", T)
    #         self.save_output(f"stage_{stage_idx}_B", B)
    #     return hook


    def forward(self, input):

        # self.register_hooks()

        F_80,F_40 = self.backbone.forward(input)
        input=F_80

        # 使用卷积将输入的 D 和 T 转换为 1 通道
        D_40 = F_40
        # print(D.shape)
        T_40 = torch.zeros(D_40.shape).to(D_40.device)
        # 使用卷积将输入的 D 和 T 转换为 1 通道
        D_80 = F_80
        # print(D.shape)
        T_80 = torch.zeros(D_80.shape).to(D_80.device)
        for i in range(self.stage_num):
            D_40, T_40,B_40 = self.decos[i](D_40, T_40)
            D_80, T_80,B_80 = self.decos[i](D_80, T_80)


        F_80_m = self.DFBM(F_80, T_80, B_80)
        F_40_m = self.DFBM(F_40, T_40, B_40)

        F_40_m = self.upsample(F_40_m)

        F=F_80_m + F_40_m
        return D_80, T_80, F,input


class Body(nn.Module):
    def __init__(self, num_classes, phi):
        super().__init__()
        depth_dict = {'nano': 0.33, 'tiny': 0.33, 's': 0.33}
        width_dict = {'nano': 0.25, 'tiny': 0.375, 's': 0.25}
        depth, width = depth_dict[phi], width_dict[phi]
        depthwise = True if phi == 'nano' else False

        self.backbone = PAFPN(depth, width, depthwise=depthwise)
        self.head = Head(num_classes, width, in_channels=[256], depthwise=depthwise)

        self.feat1 = nn.Conv2d(in_channels=64, out_channels=1, kernel_size=1, stride=1, padding=0)


    def forward(self, x):

        D_80, T_80, F_80,input = self.backbone(x)

        feat = []

        feat.append(F_80)

        outputs = self.head(feat)

        if self.training:
            return D_80, T_80, F_80, input,outputs

        else:
            return outputs

# if __name__ == '__main__':
#     net=YoloBody(num_classes=1,phi='s')
#     a=torch.randn(1,3,640,640)
#     out=net(a)
