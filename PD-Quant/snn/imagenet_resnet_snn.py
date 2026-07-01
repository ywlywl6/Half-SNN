import copy
import torch.nn.functional as F
from typing import Dict

import torch
import torch.nn as nn

from quant.quant_layer import QuantModule

from .cifar_resnet_snn import (
    _scalar_delta,
    AnalogShortcut,
    FusedStaticConv2d,
    RoundIFNode,
    ScaledLinear,
    SequenceConvIF,
    SequenceConvToStatic,
    StaticToSpikes,
)
from .recon_checkpoint import infer_default_activation_levels


def normalize_stem_mode(stem_mode: str) -> str:
    mode = (stem_mode or "post_pool_encode").strip().lower()
    if mode in ("post_pool_encode", "post-pool-encode"):
        return "post_pool_encode"
    if mode in ("input_repeat", "input-repeat", "repeat_input", "repeat-input"):
        return "input_repeat"
    raise ValueError("Unsupported stem_mode: {}".format(stem_mode))


def normalize_maxpool_mode(maxpool_mode: str) -> str:
    mode = (maxpool_mode or "sum_pool_reencode").strip().lower()
    if mode in ("sum_pool_reencode", "sum-pool-reencode"):
        return "sum_pool_reencode"
    if mode in ("temporal_pool", "temporal-pool"):
        return "temporal_pool"
    raise ValueError("Unsupported maxpool_mode: {}".format(maxpool_mode))


class SNNPreActBasicBlockImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, T: int):
        super().__init__()
        self.pre_if = StaticToSpikes(pre_scale, T)
        self.conv1 = SequenceConvIF(block.conv1, block.bn1, pre_scale, conv1_scale, T)
        self.conv2 = SequenceConvToStatic(block.conv2, block.bn2, conv1_scale, T)
        self.shortcut = AnalogShortcut(block.downsample)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(self.pre_if(x))) + self.shortcut(x)


class SNNPreActBottleneckImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, conv2_scale: float, T: int):
        super().__init__()
        self.pre_if = StaticToSpikes(pre_scale, T)
        self.conv1 = SequenceConvIF(block.conv1, block.bn1, pre_scale, conv1_scale, T)
        self.conv2 = SequenceConvIF(block.conv2, block.bn2, conv1_scale, conv2_scale, T)
        self.conv3 = SequenceConvToStatic(block.conv3, block.bn3, conv2_scale, T)
        self.shortcut = AnalogShortcut(block.downsample)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()
        self.conv2.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pre_if(x)
        out = self.conv1(out)
        out = self.conv2(out)
        out = self.conv3(out)
        return out + self.shortcut(x)


class SNNResNetMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, scales: Dict[str, float], T: int):
        super().__init__()
        self.stem = nn.Sequential(
            FusedStaticConv2d(model.conv1, model.bn1),
            copy.deepcopy(model.maxpool),
        )
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", scales, T)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", scales, T)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", scales, T)
        self.layer4 = self._convert_layer(model.layer4, "model.layer4", scales, T)
        self.final_if = StaticToSpikes(scales["model.final_act"], T)
        self.global_pool = copy.deepcopy(model.global_pool)
        self.fc = ScaledLinear(model.fc, scales["model.final_act"])

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, scales: Dict[str, float], T: int) -> nn.Sequential:
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            if hasattr(block, "conv3"):
                blocks.append(
                    SNNPreActBottleneckImageNet(
                        block=block,
                        pre_scale=float(scales[block_name + ".pre_activation1"]),
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        conv2_scale=float(scales[block_name + ".conv2"]),
                        T=T,
                    )
                )
            else:
                blocks.append(
                    SNNPreActBasicBlockImageNet(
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
        out = self.layer4(out)
        out = self.final_if(out).sum(dim=1)
        out = self.global_pool(out)
        return self.fc(out)


class SequenceQuantConvToStatic(nn.Module):
    def __init__(self, module: QuantModule, input_scale: float, T: int):
        super().__init__()
        self.current = FusedQuantSequenceConv2d(
            module=module,
            weight_scale=float(input_scale),
            bias_scale=1.0,
            T=T,
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.current(x_seq).sum(dim=1)


class AnalogQuantShortcut(nn.Module):
    def __init__(self, shortcut: nn.Module):
        super().__init__()
        if shortcut is None:
            self.mode = "identity"
            self.module = None
        elif isinstance(shortcut, QuantModule):
            self.mode = "quant_module"
            self.module = FusedQuantStaticConv2d(shortcut)
        else:
            self.mode = "module"
            self.module = copy.deepcopy(shortcut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x
        return self.module(x)


class SNNPreActBasicBlockQuantMSImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, T: int):
        super().__init__()
        self.pre_if = StaticToSpikes(pre_scale, T)
        self.conv1 = SequenceQuantConvIF(block.conv1, pre_scale, conv1_scale, T)
        self.conv2 = SequenceQuantConvToStatic(block.conv2, conv1_scale, T)
        self.shortcut = AnalogQuantShortcut(block.downsample)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(self.pre_if(x))) + self.shortcut(x)


class SNNPreActBottleneckQuantMSImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, conv2_scale: float, T: int):
        super().__init__()
        self.pre_if = StaticToSpikes(pre_scale, T)
        self.conv1 = SequenceQuantConvIF(block.conv1, pre_scale, conv1_scale, T)
        self.conv2 = SequenceQuantConvIF(block.conv2, conv1_scale, conv2_scale, T)
        self.conv3 = SequenceQuantConvToStatic(block.conv3, conv2_scale, T)
        self.shortcut = AnalogQuantShortcut(block.downsample)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()
        self.conv2.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pre_if(x)
        out = self.conv1(out)
        out = self.conv2(out)
        out = self.conv3(out)
        return out + self.shortcut(x)


class SNNResNetQuantMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, scales: Dict[str, float], T: int):
        super().__init__()
        self.stem = nn.Sequential(
            FusedQuantStaticConv2d(model.conv1),
            copy.deepcopy(model.maxpool),
        )
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", scales, T)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", scales, T)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", scales, T)
        self.layer4 = self._convert_layer(model.layer4, "model.layer4", scales, T)
        self.final_if = StaticToSpikes(scales["model.final_act"], T)
        self.global_pool = copy.deepcopy(model.global_pool)
        self.fc = ScaledQuantLinear(model.fc, scales["model.final_act"])

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, scales: Dict[str, float], T: int) -> nn.Sequential:
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            if hasattr(block, "conv3"):
                blocks.append(
                    SNNPreActBottleneckQuantMSImageNet(
                        block=block,
                        pre_scale=float(scales[block_name + ".pre_activation1"]),
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        conv2_scale=float(scales[block_name + ".conv2"]),
                        T=T,
                    )
                )
            else:
                blocks.append(
                    SNNPreActBasicBlockQuantMSImageNet(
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
        out = self.layer4(out)
        out = self.final_if(out).sum(dim=1)
        out = self.global_pool(out)
        return self.fc(out)


def _scalar_levels(point: dict) -> int:
    return int(point["n_levels"])


def _apply_activation(activation_function: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if getattr(activation_function, "inplace", False):
        x = x.clone()
    return activation_function(x)


class StaticUniformQuantizer(nn.Module):
    def __init__(self, scale: float, n_levels: int):
        super().__init__()
        if scale <= 0:
            raise ValueError("Activation scale must be positive")
        if n_levels < 2:
            raise ValueError("Number of activation levels must be at least 2")
        self.scale = float(scale)
        self.n_levels = int(n_levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        code = torch.round(x / self.scale)
        code = torch.clamp(code, 0, self.n_levels - 1)
        return code * self.scale


class StaticActivationQuantizer(nn.Module):
    def __init__(self, activation_function: nn.Module, scale: float, n_levels: int):
        super().__init__()
        self.activation_function = activation_function
        self.quantizer = StaticUniformQuantizer(scale, n_levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quantizer(_apply_activation(self.activation_function, x))


class TimeDistributedPool(nn.Module):
    def __init__(self, pool: nn.Module):
        super().__init__()
        self.pool = copy.deepcopy(pool)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        batch_size, T = x_seq.shape[:2]
        y = self.pool(x_seq.flatten(0, 1))
        return y.view(batch_size, T, *y.shape[1:])


class FusedQuantStaticConv2d(nn.Module):
    def __init__(self, module: QuantModule):
        super().__init__()
        self.register_buffer("weight", module.org_weight.detach().clone())
        if module.org_bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", module.org_bias.detach().clone())
        self.stride = module.fwd_kwargs.get("stride", 1)
        self.padding = module.fwd_kwargs.get("padding", 0)
        self.dilation = module.fwd_kwargs.get("dilation", 1)
        self.groups = module.fwd_kwargs.get("groups", 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias
        return F.conv2d(
            x,
            self.weight,
            bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class FusedQuantSequenceConv2d(nn.Module):
    def __init__(self, module: QuantModule, weight_scale: float, bias_scale: float, T: int):
        super().__init__()
        self.register_buffer("weight", module.org_weight.detach().clone() * float(weight_scale))
        if module.org_bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", module.org_bias.detach().clone() * (float(bias_scale) / float(T)))
        self.stride = module.fwd_kwargs.get("stride", 1)
        self.padding = module.fwd_kwargs.get("padding", 0)
        self.dilation = module.fwd_kwargs.get("dilation", 1)
        self.groups = module.fwd_kwargs.get("groups", 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        batch_size, T = x_seq.shape[:2]
        bias = None if self.bias is None else self.bias
        y = F.conv2d(
            x_seq.flatten(0, 1),
            self.weight,
            bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return y.view(batch_size, T, *y.shape[1:])


class SequenceQuantConvIF(nn.Module):
    def __init__(self, module: QuantModule, input_scale: float, output_scale: float, T: int):
        super().__init__()
        self.current = FusedQuantSequenceConv2d(
            module=module,
            weight_scale=float(input_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.if_node = RoundIFNode()

    def reset(self):
        self.if_node.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.if_node(self.current(x_seq))


class SequenceQuantShortcutCurrent(nn.Module):
    def __init__(self, shortcut: nn.Module, input_scale: float, output_scale: float, T: int):
        super().__init__()
        self.scale = float(input_scale) / float(output_scale)
        if shortcut is None:
            self.mode = "identity"
            self.module = None
        else:
            self.mode = "projection"
            self.module = FusedQuantSequenceConv2d(
                module=shortcut,
                weight_scale=self.scale,
                bias_scale=1.0 / float(output_scale),
                T=T,
            )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x_seq * self.scale
        return self.module(x_seq)


class ScaledQuantLinear(nn.Module):
    def __init__(self, module: QuantModule, input_scale: float):
        super().__init__()
        self.register_buffer("weight", module.org_weight.detach().clone() * float(input_scale))
        if module.org_bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", module.org_bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias
        return F.linear(x, self.weight, bias)


class StemPostPoolEncode(nn.Module):
    def __init__(self, conv1: QuantModule, maxpool: nn.Module, scale: float, n_levels: int, T: int):
        super().__init__()
        self.stem = nn.Sequential(
            FusedQuantStaticConv2d(conv1),
            StaticActivationQuantizer(conv1.activation_function, scale, n_levels),
            copy.deepcopy(maxpool),
        )
        self.encoder = StaticToSpikes(scale, T)

    def reset(self):
        self.encoder.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.stem(x))


class StemInputRepeat(nn.Module):
    def __init__(self, conv1: QuantModule, maxpool: nn.Module, scale: float, T: int, maxpool_mode: str):
        super().__init__()
        self.scale = float(scale)
        self.T = int(T)
        self.maxpool_mode = normalize_maxpool_mode(maxpool_mode)
        self.current = FusedQuantSequenceConv2d(
            module=conv1,
            weight_scale=1.0 / float(scale),
            bias_scale=1.0 / float(scale),
            T=T,
        )
        self.if_node = RoundIFNode()
        self.maxpool = copy.deepcopy(maxpool)
        self.temporal_maxpool = TimeDistributedPool(maxpool)
        self.reencoder = StaticToSpikes(scale, T)

    def reset(self):
        self.if_node.reset()
        self.reencoder.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_seq = x.unsqueeze(1).repeat(1, self.T, 1, 1, 1) / float(self.T)
        spike_seq = self.if_node(self.current(x_seq))
        if self.maxpool_mode == "temporal_pool":
            return self.temporal_maxpool(spike_seq)
        pooled = self.maxpool(spike_seq.sum(dim=1) * self.scale)
        return self.reencoder(pooled)

class SNNBasicBlockQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        input_scale: float,
        conv1_scale: float,
        output_scale: float,
        T: int,
    ):
        super().__init__()
        self.conv1 = SequenceQuantConvIF(block.conv1, input_scale, conv1_scale, T)
        self.conv2_current = FusedQuantSequenceConv2d(
            module=block.conv2,
            weight_scale=float(conv1_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.shortcut_current = SequenceQuantShortcutCurrent(block.downsample, input_scale, output_scale, T)
        self.out_if = RoundIFNode()

    def reset(self):
        self.conv1.reset()
        self.out_if.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        current = self.conv2_current(self.conv1(x_seq)) + self.shortcut_current(x_seq)
        return self.out_if(current)


class SNNBottleneckQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        input_scale: float,
        conv1_scale: float,
        conv2_scale: float,
        output_scale: float,
        T: int,
    ):
        super().__init__()
        self.conv1 = SequenceQuantConvIF(block.conv1, input_scale, conv1_scale, T)
        self.conv2 = SequenceQuantConvIF(block.conv2, conv1_scale, conv2_scale, T)
        self.conv3_current = FusedQuantSequenceConv2d(
            module=block.conv3,
            weight_scale=float(conv2_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.shortcut_current = SequenceQuantShortcutCurrent(block.downsample, input_scale, output_scale, T)
        self.out_if = RoundIFNode()

    def reset(self):
        self.conv1.reset()
        self.conv2.reset()
        self.out_if.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        current = self.conv3_current(self.conv2(self.conv1(x_seq))) + self.shortcut_current(x_seq)
        return self.out_if(current)


class SNNResNetQuantImageNet(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        scales: Dict[str, float],
        levels: Dict[str, int],
        T: int,
        stem_mode: str = "post_pool_encode",
        maxpool_mode: str = "sum_pool_reencode",
    ):
        super().__init__()
        stem_mode = normalize_stem_mode(stem_mode)
        if stem_mode == "post_pool_encode":
            self.stem = StemPostPoolEncode(model.conv1, model.maxpool, scales["model.conv1"], levels["model.conv1"], T)
        elif stem_mode == "input_repeat":
            self.stem = StemInputRepeat(model.conv1, model.maxpool, scales["model.conv1"], T, maxpool_mode)
        else:
            raise ValueError("Unsupported stem_mode: {}".format(stem_mode))
        self.layer1, scale = self._convert_layer(model.layer1, "model.layer1", scales, T, scales["model.conv1"])
        self.layer2, scale = self._convert_layer(model.layer2, "model.layer2", scales, T, scale)
        self.layer3, scale = self._convert_layer(model.layer3, "model.layer3", scales, T, scale)
        self.layer4, scale = self._convert_layer(model.layer4, "model.layer4", scales, T, scale)
        self.avgpool = copy.deepcopy(model.avgpool)
        self.fc = ScaledQuantLinear(model.fc, scale)

    @staticmethod
    def _convert_layer(
        layer: nn.Sequential,
        prefix: str,
        scales: Dict[str, float],
        T: int,
        input_scale: float,
    ):
        blocks = []
        current_scale = float(input_scale)
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            output_scale = float(scales[block_name])
            if hasattr(block, "conv3"):
                blocks.append(
                    SNNBottleneckQuantImageNet(
                        block=block,
                        input_scale=current_scale,
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        conv2_scale=float(scales[block_name + ".conv2"]),
                        output_scale=output_scale,
                        T=T,
                    )
                )
            else:
                blocks.append(
                    SNNBasicBlockQuantImageNet(
                        block=block,
                        input_scale=current_scale,
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        output_scale=output_scale,
                        T=T,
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
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = out.sum(dim=1)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def build_imagenet_resnet_snn(
    model: nn.Module,
    meta: dict,
    default_n_levels: int = None,
    stem_mode: str = "post_pool_encode",
    maxpool_mode: str = "sum_pool_reencode",
) -> nn.Module:
    scales = {point["name"]: _scalar_delta(point) for point in meta["points"]}
    point_levels = {point["name"]: _scalar_levels(point) for point in meta["points"]}
    levels = {int(point["n_levels"]) for point in meta["points"]}
    if meta.get("classifier_input_8bit"):
        raise ValueError(
            "ImageNet SNN conversion does not support classifier_input_8bit=True because it creates a mixed-level "
            "QANN and no longer corresponds to a single-T SNN."
        )
    if len(levels) != 1:
        raise ValueError(
            "All effective activation points must share the same n_levels for ImageNet SNN conversion; got {}".format(
                sorted(levels)
            )
        )
    T = infer_default_activation_levels(meta, default_n_levels=default_n_levels) - 1
    if T <= 0:
        raise ValueError("Invalid SNN simulation length derived from act_meta")
    if hasattr(model, "model"):
        model = model.model
    stem_mode = normalize_stem_mode(stem_mode)
    if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "final_act") and hasattr(model, "maxpool"):
        if stem_mode not in ("post_pool_encode", "input_repeat"):
            raise ValueError("Unsupported stem_mode for ResNetMS: {}".format(stem_mode))
        return SNNResNetQuantMSImageNet(model, scales, T)
    if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "relu"):
        return SNNResNetQuantImageNet(
            model,
            scales,
            point_levels,
            T,
            stem_mode=stem_mode,
            maxpool_mode=maxpool_mode,
        )
    if hasattr(model, "final_act") and hasattr(model, "maxpool") and hasattr(model, "layer4"):
        if stem_mode not in ("post_pool_encode", "input_repeat"):
            raise ValueError("Unsupported stem_mode for ResNetMS: {}".format(stem_mode))
        return SNNResNetMSImageNet(model, scales, T)
    raise NotImplementedError("Unsupported ImageNet model architecture for SNN conversion")
