"""Causal MS-SNN conversion using per-step contributions in ANN units.

The stem contributes stem(x) / T at each step. An IF emits delta * spike,
each affine bias contributes bias / T, and residual additions preserve time.
Only the final classifier readout sums over time. See README_full.md (Main Workflows).
"""

import copy
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import ConvNormAct

from quant.quant_layer import QuantModule, StraightThrough
from quant.fold_bn import StraightThrough as FoldStraightThrough

from .imagenet_resnet_fast_snn import FastIFNode


class FrozenQuantAffine(nn.Module):
    """Snapshot the affine parameters actually used by the loaded QANN."""

    def __init__(self, module: nn.Module, bias_divisor: int = 1):
        super().__init__()
        # Conversion expects BN to have been folded and no SE/AA operations.
        identity_types = (nn.Identity, StraightThrough, FoldStraightThrough, nn.Sequential)
        if isinstance(module, QuantModule) and any(
            not isinstance(layer, identity_types) for layer in module.norm_function.modules()
        ):
            raise ValueError("temporal conversion requires a fused affine module without additional norm operations")
        with torch.no_grad():
            if isinstance(module, QuantModule) and module.use_weight_quant:
                quantizer = module.weight_quantizer
                if hasattr(quantizer, "inited") and not quantizer.inited:
                    raise ValueError("Initialize weight quantizers before temporal SNN conversion")
                if getattr(quantizer, "soft_targets", False) or getattr(quantizer, "round_mode", "") == "stochastic":
                    raise ValueError("temporal conversion requires deterministic, hard weight quantization")
                weight = quantizer(module.weight)
                bias = module.bias
            elif isinstance(module, QuantModule):
                weight, bias = module.org_weight, module.org_bias
            else:
                weight, bias = module.weight, module.bias
            self.register_buffer("weight", weight.detach().clone())
            self.register_buffer("bias", None if bias is None else bias.detach().clone() / bias_divisor)
        if isinstance(module, QuantModule):
            self.fwd_kwargs = dict(module.fwd_kwargs)
        elif isinstance(module, nn.Conv2d):
            self.fwd_kwargs = dict(
                stride=module.stride, padding=module.padding,
                dilation=module.dilation, groups=module.groups,
            )
        else:
            self.fwd_kwargs = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dim() == 4:
            return F.conv2d(x, self.weight, self.bias, **self.fwd_kwargs)
        return F.linear(x, self.weight, self.bias)


class TimeDistributed(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        batch, steps = x_seq.shape[:2]
        output = self.module(x_seq.flatten(0, 1))
        return output.reshape(batch, steps, *output.shape[1:])


class TemporalIF(nn.Module):
    """Consume time-varying currents without repeating or averaging them."""

    def __init__(self, delta: float, signed: bool):
        super().__init__()
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("temporal IF activation delta must be finite and positive")
        self.delta = float(delta)
        self.if_node = FastIFNode(signed=signed)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.if_node(x_seq / self.delta) * self.delta


def _temporal_shortcut(module: nn.Module, T: int) -> nn.Module:
    if module is None:
        return nn.Identity()
    if isinstance(module, (QuantModule, nn.Conv2d)):
        return TimeDistributed(FrozenQuantAffine(module, bias_divisor=T))
    if isinstance(module, (nn.Sequential, ConvNormAct)):
        return nn.Sequential(*[_temporal_shortcut(child, T) for child in module.children()])
    if isinstance(module, (nn.Identity, StraightThrough, FoldStraightThrough, nn.AvgPool2d, nn.MaxPool2d)):
        return TimeDistributed(copy.deepcopy(module))
    raise NotImplementedError("Unsupported temporal MS shortcut: {}".format(type(module).__name__))


class TemporalMSBlock(nn.Module):
    def __init__(self, block: nn.Module, prefix: str, scales: dict, T: int, signed: bool):
        super().__init__()
        layers = [
            ("pre_if", TemporalIF(scales[prefix + ".pre_activation1"], signed)),
            ("conv1", TimeDistributed(FrozenQuantAffine(block.conv1, bias_divisor=T))),
            ("conv1_if", TemporalIF(scales[prefix + ".conv1"], signed)),
            ("conv2", TimeDistributed(FrozenQuantAffine(block.conv2, bias_divisor=T))),
        ]
        if hasattr(block, "conv3"):
            layers.extend([
                ("conv2_if", TemporalIF(scales[prefix + ".conv2"], signed)),
                ("conv3", TimeDistributed(FrozenQuantAffine(block.conv3, bias_divisor=T))),
            ])
        self.residual = nn.Sequential(OrderedDict(layers))
        self.shortcut = _temporal_shortcut(block.downsample, T)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.residual(x_seq) + self.shortcut(x_seq)


class TemporalMSNet(nn.Module):
    """ResNetMS/RegNetX-MS with a single shared time axis across all blocks.

    forward accepts a static image [B,C,H,W] or raw per-step images [B,T,C,H,W].
    forward_sequence returns per-step logit contributions, useful for checking
    causality; forward sums those contributions. IF state is local to each call.
    """

    def __init__(self, model: nn.Module, scales: dict, T: int, signed: bool = True):
        super().__init__()
        self.T = int(T)
        if self.T <= 0:
            raise ValueError("temporal SNN requires a positive simulation length")
        is_regnet = hasattr(model, "s1") and hasattr(model, "final_conv")
        if is_regnet:
            self.stem = FrozenQuantAffine(model.stem.conv)
            stage_names = ("s1", "s2", "s3", "s4")
            final_scale = scales["model.final_conv"]
            pool, drop, fc = model.head.global_pool, model.head.drop, model.head.fc
        else:
            self.stem = nn.Sequential(FrozenQuantAffine(model.conv1), copy.deepcopy(model.maxpool))
            stage_names = ("layer1", "layer2", "layer3", "layer4")
            final_scale = scales["model.final_act"]
            pool, drop, fc = model.global_pool, nn.Identity(), model.fc
        stages = []
        for stage_name in stage_names:
            blocks = [
                (name, TemporalMSBlock(block, "model.{}.{}".format(stage_name, name), scales, T, signed))
                for name, block in getattr(model, stage_name).named_children()
            ]
            stages.append((stage_name, nn.Sequential(OrderedDict(blocks))))
        self.stages = nn.Sequential(OrderedDict(stages))
        self.final_if = TemporalIF(final_scale, signed)
        self.global_pool = TimeDistributed(copy.deepcopy(pool))
        self.drop = TimeDistributed(copy.deepcopy(drop))
        self.fc = TimeDistributed(FrozenQuantAffine(fc, bias_divisor=T))

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            # The static stem can be computed once: identical per-step inputs
            # give identical stem outputs, including spatial max-pooling.
            out = self.stem(x) / self.T
            out = out.unsqueeze(1).expand(-1, self.T, -1, -1, -1)
        elif x.dim() == 5 and x.shape[1] == self.T:
            batch = x.shape[0]
            out = self.stem(x.flatten(0, 1)) / self.T
            out = out.reshape(batch, self.T, *out.shape[1:])
        else:
            raise ValueError("Expected [B,C,H,W] or [B,T,C,H,W] with T={}".format(self.T))
        out = self.stages(out)
        out = self.final_if(out)
        out = self.global_pool(out).flatten(2)
        return self.fc(self.drop(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x).sum(dim=1)
