import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .shortcut_meta import list_identity_shortcut_block_names, get_identity_shortcut_scales

try:
    from spikingjelly.clock_driven import neuron
except ImportError:
    try:
        from spikingjelly.activation_based import neuron
    except ImportError as exc:
        raise ImportError(
            "Failed to import SpikingJelly neuron modules from the active Python environment."
        ) from exc


def _scalar_delta(point: dict) -> float:
    value = point["delta"]
    if isinstance(value, (list, tuple)):
        raise ValueError("Only scalar activation scales are supported for CIFAR SNN conversion")
    return float(value)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    weight = conv.weight.detach().clone()
    if conv.bias is None:
        bias = torch.zeros(conv.out_channels, dtype=weight.dtype, device=weight.device)
    else:
        bias = conv.bias.detach().clone()

    bn_weight = bn.weight.detach().clone()
    bn_bias = bn.bias.detach().clone()
    running_mean = bn.running_mean.detach().clone()
    running_var = bn.running_var.detach().clone()
    scale = bn_weight / torch.sqrt(running_var + bn.eps)

    fused_weight = weight * scale.view(-1, 1, 1, 1)
    fused_bias = bn_bias + (bias - running_mean) * scale
    return fused_weight, fused_bias


def _is_empty_shortcut(module: nn.Module) -> bool:
    return module is None or (isinstance(module, nn.Sequential) and len(module) == 0)


def _time_distributed(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    batch_size, T = x.shape[:2]
    y = module(x.flatten(0, 1))
    return y.view(batch_size, T, *y.shape[1:])


def normalize_snn_route(route: str) -> str:
    route_key = (route or "default").strip().lower()
    if route_key in ("default",):
        return "default"
    if route_key in ("sdrn", "spiking deep residual networks"):
        return "sdrn"
    if route_key in ("identity1", "identity_shortcut_1", "identity shortcut = 1"):
        return "identity1"
    raise ValueError("Unsupported snn_route: {}".format(route))


class RoundIFNode(nn.Module):
    def __init__(self):
        super().__init__()
        self.neuron = neuron.IFNode(v_threshold=1.0, v_reset=None)
        self._primed = False

    def reset(self):
        self.neuron.reset()
        self._primed = False

    def forward_step(self, x: torch.Tensor) -> torch.Tensor:
        if not self._primed:
            self.neuron(torch.ones_like(x) * 0.5)
            self._primed = True
        return self.neuron(x)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        spikes = []
        for dt in range(x_seq.shape[1]):
            spikes.append(self.forward_step(x_seq[:, dt]))
        return torch.stack(spikes, dim=1)


class StaticToSpikes(nn.Module):
    def __init__(self, scale: float, T: int):
        super().__init__()
        if scale <= 0:
            raise ValueError("Activation scale must be positive")
        if T <= 0:
            raise ValueError("SNN simulation length T must be positive")
        self.scale = float(scale)
        self.T = int(T)
        self.if_node = RoundIFNode()

    def reset(self):
        self.if_node.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current = x / (self.scale * self.T)
        spikes = []
        for _ in range(self.T):
            spikes.append(self.if_node.forward_step(current))
        return torch.stack(spikes, dim=1)


class FusedStaticConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, weight_scale: float = 1.0, bias_scale: float = 1.0):
        super().__init__()
        weight, bias = _fuse_conv_bn(conv, bn)
        self.register_buffer("weight", weight * float(weight_scale))
        self.register_buffer("bias", bias * float(bias_scale))
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class FusedSequenceConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, weight_scale: float, bias_scale: float, T: int):
        super().__init__()
        weight, bias = _fuse_conv_bn(conv, bn)
        self.register_buffer("weight", weight * float(weight_scale))
        self.register_buffer("bias", bias * float(bias_scale) / float(T))
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        batch_size, T = x_seq.shape[:2]
        y = F.conv2d(
            x_seq.flatten(0, 1),
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return y.view(batch_size, T, *y.shape[1:])


class SequenceConvIF(nn.Module):
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, input_scale: float, output_scale: float, T: int):
        super().__init__()
        self.current = FusedSequenceConv2d(
            conv=conv,
            bn=bn,
            weight_scale=float(input_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.if_node = RoundIFNode()

    def reset(self):
        self.if_node.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.if_node(self.current(x_seq))


class SequenceConvToStatic(nn.Module):
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, input_scale: float, T: int):
        super().__init__()
        self.current = FusedSequenceConv2d(
            conv=conv,
            bn=bn,
            weight_scale=float(input_scale),
            bias_scale=1.0,
            T=T,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.current(x_seq).sum(dim=1)


class SequenceShortcutCurrent(nn.Module):
    def __init__(
        self,
        shortcut: nn.Module,
        input_scale: float,
        output_scale: float,
        T: int,
        identity_scale: Optional[float] = None,
    ):
        super().__init__()
        self.scale = float(input_scale) / float(output_scale)
        self.identity_scale = None if identity_scale is None else float(identity_scale)
        self.mode = "module"

        if _is_empty_shortcut(shortcut):
            self.mode = "identity"
            self.module = None
        elif isinstance(shortcut, nn.Sequential) and len(shortcut) >= 2 and isinstance(shortcut[0], nn.Conv2d):
            self.mode = "projection"
            self.module = FusedSequenceConv2d(
                conv=shortcut[0],
                bn=shortcut[1],
                weight_scale=self.scale,
                bias_scale=1.0 / float(output_scale),
                T=T,
            )
        else:
            self.module = copy.deepcopy(shortcut)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            scale = self.scale if self.identity_scale is None else self.identity_scale
            return x_seq * scale
        if self.mode == "projection":
            return self.module(x_seq)
        return _time_distributed(x_seq, self.module) * self.scale


class AnalogShortcut(nn.Module):
    def __init__(self, shortcut: nn.Module):
        super().__init__()
        self.mode = "module"

        if _is_empty_shortcut(shortcut):
            self.mode = "identity"
            self.module = None
        elif isinstance(shortcut, nn.Sequential) and len(shortcut) >= 2 and isinstance(shortcut[0], nn.Conv2d):
            self.mode = "projection"
            self.module = FusedStaticConv2d(shortcut[0], shortcut[1])
        else:
            self.module = copy.deepcopy(shortcut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x
        return self.module(x)


class ScaledLinear(nn.Module):
    def __init__(self, linear: nn.Linear, input_scale: float):
        super().__init__()
        self.register_buffer("weight", linear.weight.detach().clone() * float(input_scale))
        if linear.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", linear.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias
        return F.linear(x, self.weight, bias)


class SNNBasicBlockCifar(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        input_scale: float,
        conv1_scale: float,
        output_scale: float,
        T: int,
        identity_shortcut_scale: Optional[float] = None,
    ):
        super().__init__()
        self.conv1 = SequenceConvIF(block.conv1, block.bn1, input_scale, conv1_scale, T)
        self.conv2_current = FusedSequenceConv2d(
            conv=block.conv2,
            bn=block.bn2,
            weight_scale=float(conv1_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.shortcut_current = SequenceShortcutCurrent(
            block.shortcut,
            input_scale,
            output_scale,
            T,
            identity_scale=identity_shortcut_scale,
        )
        self.out_if = RoundIFNode()

    def reset(self):
        self.conv1.reset()
        self.out_if.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        current = self.conv2_current(self.conv1(x_seq)) + self.shortcut_current(x_seq)
        return self.out_if(current)


class SNNPreActBasicBlockCifar(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, T: int):
        super().__init__()
        self.pre_if = StaticToSpikes(pre_scale, T)
        self.conv1 = SequenceConvIF(block.conv1, block.bn1, pre_scale, conv1_scale, T)
        self.conv2 = SequenceConvToStatic(block.conv2, block.bn2, conv1_scale, T)
        self.shortcut = AnalogShortcut(block.shortcut)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(self.pre_if(x))) + self.shortcut(x)


class SNNResNetCifar(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        scales: Dict[str, float],
        T: int,
        identity_shortcut_scales: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.identity_shortcut_scales = identity_shortcut_scales or {}
        self.stem = FusedStaticConv2d(model.conv1, model.bn1)
        self.stem_if = StaticToSpikes(scales["model.conv1"], T)
        self.layer1, scale = self._convert_layer(model.layer1, "model.layer1", scales, T, scales["model.conv1"])
        self.layer2, scale = self._convert_layer(model.layer2, "model.layer2", scales, T, scale)
        self.layer3, scale = self._convert_layer(model.layer3, "model.layer3", scales, T, scale)
        self.avgpool = copy.deepcopy(model.avgpool)
        self.linear = ScaledLinear(model.linear, scale)

    def _convert_layer(
        self,
        layer: nn.Sequential,
        prefix: str,
        scales: Dict[str, float],
        T: int,
        input_scale: float,
    ) -> Tuple[nn.Sequential, float]:
        blocks = []
        current_scale = float(input_scale)
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            output_scale = float(scales[block_name])
            conv1_scale = float(scales[block_name + ".conv1"])
            blocks.append(
                SNNBasicBlockCifar(
                    block=block,
                    input_scale=current_scale,
                    conv1_scale=conv1_scale,
                    output_scale=output_scale,
                    T=T,
                    identity_shortcut_scale=self.identity_shortcut_scales.get(block_name),
                )
            )
            current_scale = output_scale
        return nn.Sequential(*blocks), current_scale

    def _reset_state(self):
        for module in self.modules():
            if module is self:
                continue
            reset = getattr(module, "reset", None)
            if callable(reset):
                reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._reset_state()
        out = self.stem_if(self.stem(x))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.sum(dim=1)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.linear(out)


class SNNResNetMSCifar(nn.Module):
    def __init__(self, model: nn.Module, scales: Dict[str, float], T: int):
        super().__init__()
        self.stem = FusedStaticConv2d(model.conv1, model.bn1)
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", scales, T)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", scales, T)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", scales, T)
        self.final_if = StaticToSpikes(scales["model.final_relu"], T)
        self.avgpool = copy.deepcopy(model.avgpool)
        self.linear = ScaledLinear(model.linear, scales["model.final_relu"])

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, scales: Dict[str, float], T: int) -> nn.Sequential:
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            blocks.append(
                SNNPreActBasicBlockCifar(
                    block=block,
                    pre_scale=float(scales[block_name + ".pre_activation1"]),
                    conv1_scale=float(scales[block_name + ".conv1"]),
                    T=T,
                )
            )
        return nn.Sequential(*blocks)

    def _reset_state(self):
        for module in self.modules():
            if module is self:
                continue
            reset = getattr(module, "reset", None)
            if callable(reset):
                reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._reset_state()
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.final_if(out).sum(dim=1)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.linear(out)


def build_cifar_resnet_snn(
    model: nn.Module, meta: dict, snn_route: str = "default", shortcut_meta: Optional[dict] = None
) -> nn.Module:
    scales = {point["name"]: _scalar_delta(point) for point in meta["points"]}
    levels = {int(point["n_levels"]) for point in meta["points"]}
    if len(levels) != 1:
        raise ValueError("All effective activation points must share the same n_levels for CIFAR SNN conversion")
    T = next(iter(levels)) - 1
    if T <= 0:
        raise ValueError("Invalid SNN simulation length derived from act_meta")
    route_key = normalize_snn_route(snn_route)

    if hasattr(model, "final_relu") and not hasattr(model, "relu"):
        if route_key != "default":
            raise NotImplementedError("Non-default snn_route is currently only supported for resnet20")
        return SNNResNetMSCifar(model, scales, T)
    if hasattr(model, "relu"):
        identity_shortcut_scales = {}
        if route_key == "sdrn":
            if shortcut_meta is None:
                raise ValueError("shortcut_meta is required for the 'Spiking Deep Residual Networks' route")
            identity_shortcut_scales = get_identity_shortcut_scales(shortcut_meta)
        elif route_key == "identity1":
            identity_shortcut_scales = {block_name: 1.0 for block_name in list_identity_shortcut_block_names(model)}
        return SNNResNetCifar(model, scales, T, identity_shortcut_scales=identity_shortcut_scales)
    raise NotImplementedError("Unsupported CIFAR model architecture for SNN conversion")
