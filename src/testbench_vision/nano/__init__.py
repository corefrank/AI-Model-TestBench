"""Inference-only adaptation of Megvii YOLOX Nano. See LICENSE.txt.
Head rewritten for raw prediction output. No losses or training methods.
Copyright (c) Megvii Inc. All rights reserved. Apache-2.0.
"""

import torch
from torch import nn
from .network_blocks import BaseConv, DWConv
from .yolo_pafpn import YOLOPAFPN


class NanoHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stems = nn.ModuleList(BaseConv(ch, 64, 1, 1) for ch in (64, 128, 256))
        for branch in ("cls", "reg"):
            setattr(
                self,
                branch + "_convs",
                nn.ModuleList(
                    nn.Sequential(DWConv(64, 64, 3), DWConv(64, 64, 3)) for _ in range(3)
                ),
            )
        for branch, classes in (("cls", 80), ("reg", 4), ("obj", 1)):
            setattr(
                self, branch + "_preds", nn.ModuleList(nn.Conv2d(64, classes, 1) for _ in range(3))
            )

    def forward(self, features):
        predictions = []
        for i, f in enumerate(features):
            stem = self.stems[i](f)
            loc = self.reg_convs[i](stem)
            cls = self.cls_convs[i](stem)
            outputs = (
                self.reg_preds[i](loc),
                self.obj_preds[i](loc).sigmoid(),
                self.cls_preds[i](cls).sigmoid(),
            )
            predictions.append(torch.cat(outputs, 1).flatten(2))
        return torch.cat(predictions, 2).transpose(1, 2)


class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = YOLOPAFPN(0.33, 0.25, depthwise=True)
        self.head = NanoHead()
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps = 0.001
                layer.momentum = 0.03

    def forward(self, x):
        return self.head(self.backbone(x))
