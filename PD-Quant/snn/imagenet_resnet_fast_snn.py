from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant.quant_layer import QuantModule

from .cifar_resnet_snn import _scalar_delta
from .imagenet_resnet_snn import (
    AnalogQuantShortcut,
    FusedQuantSequenceConv2d,
    FusedQuantStaticConv2d,
    ScaledQuantLinear,
    SequenceQuantConvToStatic,
    SequenceQuantShortcutCurrent,
    StaticActivationQuantizer,
    TimeDistributedPool,
    _scalar_levels,
    normalize_maxpool_mode,
    normalize_stem_mode,
)
from .recon_checkpoint import infer_default_activation_levels


def normalize_conversion_mode(conversion_mode: str) -> str:
    mode = (conversion_mode or "temporal").strip().lower()
    if mode == "temporal":
        return "temporal"
    if mode in ("threshold", "fast_snn", "fast-snn"):
        return "threshold"
    if mode in ("scaled", "scale", "pdq"):
        return "scaled"
    raise ValueError("Unsupported conversion_mode: {}".format(conversion_mode))


def _scalar_threshold(point: dict) -> float:
    if "clip_max" in point:
        value = point["clip_max"]
    else:
        value = float(point["delta"]) * (int(point["n_levels"]) - 1)
    if isinstance(value, (list, tuple)):
        raise ValueError("Only scalar activation thresholds are supported for ImageNet Fast-SNN conversion")
    return float(value)


def _ensure_sequence(x: torch.Tensor, T: int) -> torch.Tensor:
    if x.dim() in (2, 4):
        repeat_shape = [1, T] + [1] * (x.dim() - 1)
        return x.unsqueeze(1).repeat(*repeat_shape)
    if x.dim() in (3, 5):
        return x
    raise ValueError("Unsupported tensor shape for SNN sequence conversion: {}".format(tuple(x.shape)))


def _time_distributed_pool(x_seq: torch.Tensor, pool: nn.Module) -> torch.Tensor:
    x_seq = _ensure_sequence(x_seq, 1) if x_seq.dim() in (2, 4) else x_seq
    batch_size, T = x_seq.shape[:2]
    y = pool(x_seq.flatten(0, 1))
    return y.view(batch_size, T, *y.shape[1:])


def _is_regnet_ms_quant_model(model: nn.Module) -> bool:
    return (
        hasattr(model, "stem")
        and isinstance(getattr(model.stem, "conv", None), QuantModule)
        and all(hasattr(model, stage_name) for stage_name in ("s1", "s2", "s3", "s4"))
        and hasattr(model, "final_conv")
        and hasattr(model, "head")
        and isinstance(getattr(model.head, "fc", None), QuantModule)
    )


class FastIFNode(nn.Module):
    """Fast-SNN IF node with optional signed inhibitory spikes."""

    def __init__(self, signed: bool = True, negative_threshold: float = -1e-3):
        super().__init__()
        self.signed = bool(signed)
        self.negative_threshold = float(negative_threshold)

    def reset(self):
        pass

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        membrane = torch.ones_like(x_seq[:, 0]) * 0.5
        sum_spikes = torch.zeros_like(membrane)
        spike_train = []

        for dt in range(x_seq.shape[1]):
            membrane = membrane + x_seq[:, dt]
            spikes = membrane >= 1.0
            spikes_f = spikes.to(dtype=x_seq.dtype)
            membrane = membrane - spikes_f

            if self.signed:
                inhibit = (membrane <= self.negative_threshold) & (sum_spikes > 0)
                inhibit_f = inhibit.to(dtype=x_seq.dtype)
                membrane = membrane + inhibit_f
                sum_spikes = sum_spikes + spikes_f - inhibit_f
                spike_train.append(spikes_f - inhibit_f)
            else:
                sum_spikes = sum_spikes + spikes_f
                spike_train.append(spikes_f)

        return torch.stack(spike_train, dim=1)


class SpikeActivation(nn.Module):
    def __init__(self, threshold: float, T: int, signed: bool = True):
        super().__init__()
        if threshold <= 0:
            raise ValueError("Activation threshold must be positive")
        if T <= 0:
            raise ValueError("SNN simulation length T must be positive")
        self.threshold = float(threshold)
        self.T = int(T)
        self.signed = bool(signed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x, self.T)
        threshold = x.new_tensor(self.threshold)
        membrane = torch.full_like(x[:, 0], 0.5 * self.threshold)
        sum_spikes = torch.zeros_like(membrane)
        spike_train = torch.zeros_like(x)

        for dt in range(self.T):
            membrane = membrane + x[:, dt]
            spikes = membrane >= threshold
            membrane = torch.where(spikes, membrane - threshold, membrane)
            spikes = spikes.to(x.dtype)
            sum_spikes = sum_spikes + spikes

            if self.signed:
                inhibit = (membrane <= -1e-3) & (sum_spikes > 0)
                membrane = torch.where(inhibit, membrane + threshold, membrane)
                inhibit = inhibit.to(x.dtype)
                sum_spikes = sum_spikes - inhibit
            else:
                inhibit = torch.zeros_like(spikes)

            spike_train[:, dt] = spikes - inhibit

        return spike_train * threshold


class TimeDistributedQuantModule(nn.Module):
    def __init__(self, module: QuantModule):
        super().__init__()
        self.register_buffer("weight", module.org_weight.detach().clone())
        if module.org_bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", module.org_bias.detach().clone())
        self.fwd_kwargs = dict(module.fwd_kwargs)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_seq = _ensure_sequence(x_seq, 1) if x_seq.dim() in (2, 4) else x_seq
        batch_size, T = x_seq.shape[:2]
        bias = None if self.bias is None else self.bias
        if self.weight.dim() == 4:
            y = F.conv2d(x_seq.flatten(0, 1), self.weight, bias, **self.fwd_kwargs)
        else:
            y = F.linear(x_seq.flatten(0, 1), self.weight, bias)
        return y.view(batch_size, T, *y.shape[1:])


class TimeDistributedShortcut(nn.Module):
    def __init__(self, shortcut: nn.Module):
        super().__init__()
        if shortcut is None:
            self.mode = "identity"
            self.module = None
        elif isinstance(shortcut, QuantModule):
            self.mode = "quant_module"
            self.module = TimeDistributedQuantModule(shortcut)
        else:
            self.mode = "module"
            self.module = shortcut

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return _ensure_sequence(x_seq, 1) if x_seq.dim() in (2, 4) else x_seq
        if self.mode == "quant_module":
            return self.module(x_seq)
        return _time_distributed_pool(x_seq, self.module)


class TimeDistributedClassifier(nn.Module):
    def __init__(self, pool: nn.Module, fc: QuantModule):
        super().__init__()
        self.pool = pool
        self.fc = TimeDistributedQuantModule(fc)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_seq = _time_distributed_pool(x_seq, self.pool)
        if x_seq.dim() > 3:
            x_seq = torch.flatten(x_seq, 2)
        return self.fc(x_seq)


class ThresholdSNNBasicBlockQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        block_threshold: float,
        conv1_threshold: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.conv1 = TimeDistributedQuantModule(block.conv1)
        self.conv2 = TimeDistributedQuantModule(block.conv2)
        self.shortcut = TimeDistributedShortcut(block.downsample)
        self.conv1_spike = SpikeActivation(conv1_threshold, T, signed=signed)
        self.block_spike = SpikeActivation(block_threshold, T, signed=signed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv1_spike(out)
        out = self.conv2(out)
        out = out + identity
        return self.block_spike(out)


class ThresholdSNNBottleneckQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        block_threshold: float,
        conv1_threshold: float,
        conv2_threshold: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.conv1 = TimeDistributedQuantModule(block.conv1)
        self.conv2 = TimeDistributedQuantModule(block.conv2)
        self.conv3 = TimeDistributedQuantModule(block.conv3)
        self.shortcut = TimeDistributedShortcut(block.downsample)
        self.conv1_spike = SpikeActivation(conv1_threshold, T, signed=signed)
        self.conv2_spike = SpikeActivation(conv2_threshold, T, signed=signed)
        self.block_spike = SpikeActivation(block_threshold, T, signed=signed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv1_spike(out)
        out = self.conv2(out)
        out = self.conv2_spike(out)
        out = self.conv3(out)
        out = out + identity
        return self.block_spike(out)


class ThresholdSNNResNetQuantImageNet(nn.Module):
    def __init__(self, model: nn.Module, thresholds: Dict[str, float], T: int, signed: bool = True):
        super().__init__()
        self.T = int(T)
        self.conv1 = TimeDistributedQuantModule(model.conv1)
        self.stem_spike = SpikeActivation(thresholds["model.conv1"], T, signed=signed)
        self.maxpool = model.maxpool
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", thresholds, T, signed=signed)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", thresholds, T, signed=signed)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", thresholds, T, signed=signed)
        self.layer4 = self._convert_layer(model.layer4, "model.layer4", thresholds, T, signed=signed)
        self.classifier = TimeDistributedClassifier(model.avgpool, model.fc)

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, thresholds: Dict[str, float], T: int, signed: bool):
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            if hasattr(block, "conv3"):
                blocks.append(
                    ThresholdSNNBottleneckQuantImageNet(
                        block=block,
                        block_threshold=thresholds[block_name],
                        conv1_threshold=thresholds[block_name + ".conv1"],
                        conv2_threshold=thresholds[block_name + ".conv2"],
                        T=T,
                        signed=signed,
                    )
                )
            else:
                blocks.append(
                    ThresholdSNNBasicBlockQuantImageNet(
                        block=block,
                        block_threshold=thresholds[block_name],
                        conv1_threshold=thresholds[block_name + ".conv1"],
                        T=T,
                        signed=signed,
                    )
                )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(_ensure_sequence(x, self.T))
        out = self.stem_spike(out)
        out = _time_distributed_pool(out, self.maxpool)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return self.classifier(out).sum(dim=1)


class ThresholdSNNPreActBasicBlockQuantMSImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_threshold: float, conv1_threshold: float, T: int, signed: bool = True):
        super().__init__()
        self.T = int(T)
        self.pre_spike = SpikeActivation(pre_threshold, T, signed=signed)
        self.conv1 = TimeDistributedQuantModule(block.conv1)
        self.conv1_spike = SpikeActivation(conv1_threshold, T, signed=signed)
        self.conv2 = TimeDistributedQuantModule(block.conv2)
        self.shortcut = TimeDistributedShortcut(block.downsample)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(_ensure_sequence(x, self.T))
        out = self.pre_spike(x)
        out = self.conv1(out)
        out = self.conv1_spike(out)
        out = self.conv2(out)
        return out + identity


class ThresholdSNNPreActBottleneckQuantMSImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        pre_threshold: float,
        conv1_threshold: float,
        conv2_threshold: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.T = int(T)
        self.pre_spike = SpikeActivation(pre_threshold, T, signed=signed)
        self.conv1 = TimeDistributedQuantModule(block.conv1)
        self.conv1_spike = SpikeActivation(conv1_threshold, T, signed=signed)
        self.conv2 = TimeDistributedQuantModule(block.conv2)
        self.conv2_spike = SpikeActivation(conv2_threshold, T, signed=signed)
        self.conv3 = TimeDistributedQuantModule(block.conv3)
        self.shortcut = TimeDistributedShortcut(block.downsample)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(_ensure_sequence(x, self.T))
        out = self.pre_spike(x)
        out = self.conv1(out)
        out = self.conv1_spike(out)
        out = self.conv2(out)
        out = self.conv2_spike(out)
        out = self.conv3(out)
        return out + identity


class ThresholdSNNResNetQuantMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, thresholds: Dict[str, float], T: int, signed: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            FusedQuantStaticConv2d(model.conv1),
            model.maxpool,
        )
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", thresholds, T, signed=signed)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", thresholds, T, signed=signed)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", thresholds, T, signed=signed)
        self.layer4 = self._convert_layer(model.layer4, "model.layer4", thresholds, T, signed=signed)
        self.final_spike = SpikeActivation(thresholds["model.final_act"], T, signed=signed)
        self.classifier = TimeDistributedClassifier(model.global_pool, model.fc)

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, thresholds: Dict[str, float], T: int, signed: bool):
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            if hasattr(block, "conv3"):
                blocks.append(
                    ThresholdSNNPreActBottleneckQuantMSImageNet(
                        block=block,
                        pre_threshold=thresholds[block_name + ".pre_activation1"],
                        conv1_threshold=thresholds[block_name + ".conv1"],
                        conv2_threshold=thresholds[block_name + ".conv2"],
                        T=T,
                        signed=signed,
                    )
                )
            else:
                blocks.append(
                    ThresholdSNNPreActBasicBlockQuantMSImageNet(
                        block=block,
                        pre_threshold=thresholds[block_name + ".pre_activation1"],
                        conv1_threshold=thresholds[block_name + ".conv1"],
                        T=T,
                        signed=signed,
                    )
                )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.final_spike(out)
        return self.classifier(out).sum(dim=1)


class ThresholdSNNRegNetQuantMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, thresholds: Dict[str, float], T: int, signed: bool = True):
        super().__init__()
        self.stem = FusedQuantStaticConv2d(model.stem.conv)
        self.s1 = self._convert_stage(model.s1, "model.s1", thresholds, T, signed=signed)
        self.s2 = self._convert_stage(model.s2, "model.s2", thresholds, T, signed=signed)
        self.s3 = self._convert_stage(model.s3, "model.s3", thresholds, T, signed=signed)
        self.s4 = self._convert_stage(model.s4, "model.s4", thresholds, T, signed=signed)
        self.final_spike = SpikeActivation(thresholds["model.final_conv"], T, signed=signed)
        self.classifier = TimeDistributedClassifier(model.head.global_pool, model.head.fc)

    @staticmethod
    def _convert_stage(stage: nn.Sequential, prefix: str, thresholds: Dict[str, float], T: int, signed: bool):
        blocks = []
        for name, block in stage.named_children():
            block_name = "{}.{}".format(prefix, name)
            blocks.append(
                ThresholdSNNPreActBottleneckQuantMSImageNet(
                    block=block,
                    pre_threshold=thresholds[block_name + ".pre_activation1"],
                    conv1_threshold=thresholds[block_name + ".conv1"],
                    conv2_threshold=thresholds[block_name + ".conv2"],
                    T=T,
                    signed=signed,
                )
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.s1(out)
        out = self.s2(out)
        out = self.s3(out)
        out = self.s4(out)
        out = self.final_spike(out)
        return self.classifier(out).sum(dim=1)


class FastStaticToSpikes(nn.Module):
    def __init__(self, scale: float, T: int, signed: bool = True):
        super().__init__()
        if scale <= 0:
            raise ValueError("Activation scale must be positive")
        if T <= 0:
            raise ValueError("SNN simulation length T must be positive")
        self.scale = float(scale)
        self.T = int(T)
        self.if_node = FastIFNode(signed=signed)

    def reset(self):
        self.if_node.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current = x / (self.scale * self.T)
        x_seq = current.unsqueeze(1).expand(-1, self.T, *([-1] * (current.dim() - 1)))
        return self.if_node(x_seq)


class FastSequenceQuantConvIF(nn.Module):
    def __init__(self, module: QuantModule, input_scale: float, output_scale: float, T: int, signed: bool = True):
        super().__init__()
        self.current = FusedQuantSequenceConv2d(
            module=module,
            weight_scale=float(input_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.if_node = FastIFNode(signed=signed)

    def reset(self):
        self.if_node.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.if_node(self.current(x_seq))


class FastStemPostPoolEncode(nn.Module):
    def __init__(self, conv1: QuantModule, maxpool: nn.Module, scale: float, n_levels: int, T: int, signed: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            FusedQuantStaticConv2d(conv1),
            StaticActivationQuantizer(conv1.activation_function, scale, n_levels),
            maxpool,
        )
        self.encoder = FastStaticToSpikes(scale, T, signed=signed)

    def reset(self):
        self.encoder.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.stem(x))


class FastStemInputRepeat(nn.Module):
    def __init__(self, conv1: QuantModule, maxpool: nn.Module, scale: float, T: int, maxpool_mode: str, signed: bool = True):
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
        self.if_node = FastIFNode(signed=signed)
        self.maxpool = maxpool
        self.temporal_maxpool = TimeDistributedPool(maxpool)
        self.reencoder = FastStaticToSpikes(scale, T, signed=signed)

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

class FastSNNPreActBasicBlockQuantMSImageNet(nn.Module):
    def __init__(self, block: nn.Module, pre_scale: float, conv1_scale: float, T: int, signed: bool = True):
        super().__init__()
        self.pre_if = FastStaticToSpikes(pre_scale, T, signed=signed)
        self.conv1 = FastSequenceQuantConvIF(block.conv1, pre_scale, conv1_scale, T, signed=signed)
        self.conv2 = SequenceQuantConvToStatic(block.conv2, conv1_scale, T)
        self.shortcut = AnalogQuantShortcut(block.downsample)

    def reset(self):
        self.pre_if.reset()
        self.conv1.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(self.pre_if(x))) + self.shortcut(x)


class FastSNNPreActBottleneckQuantMSImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        pre_scale: float,
        conv1_scale: float,
        conv2_scale: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.pre_if = FastStaticToSpikes(pre_scale, T, signed=signed)
        self.conv1 = FastSequenceQuantConvIF(block.conv1, pre_scale, conv1_scale, T, signed=signed)
        self.conv2 = FastSequenceQuantConvIF(block.conv2, conv1_scale, conv2_scale, T, signed=signed)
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


class FastSNNResNetQuantMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, scales: Dict[str, float], T: int, signed: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            FusedQuantStaticConv2d(model.conv1),
            model.maxpool,
        )
        self.layer1 = self._convert_layer(model.layer1, "model.layer1", scales, T, signed=signed)
        self.layer2 = self._convert_layer(model.layer2, "model.layer2", scales, T, signed=signed)
        self.layer3 = self._convert_layer(model.layer3, "model.layer3", scales, T, signed=signed)
        self.layer4 = self._convert_layer(model.layer4, "model.layer4", scales, T, signed=signed)
        self.final_if = FastStaticToSpikes(scales["model.final_act"], T, signed=signed)
        self.global_pool = model.global_pool
        self.fc = ScaledQuantLinear(model.fc, scales["model.final_act"])

    @staticmethod
    def _convert_layer(layer: nn.Sequential, prefix: str, scales: Dict[str, float], T: int, signed: bool) -> nn.Sequential:
        blocks = []
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            if hasattr(block, "conv3"):
                blocks.append(
                    FastSNNPreActBottleneckQuantMSImageNet(
                        block=block,
                        pre_scale=float(scales[block_name + ".pre_activation1"]),
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        conv2_scale=float(scales[block_name + ".conv2"]),
                        T=T,
                        signed=signed,
                    )
                )
            else:
                blocks.append(
                    FastSNNPreActBasicBlockQuantMSImageNet(
                        block=block,
                        pre_scale=float(scales[block_name + ".pre_activation1"]),
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        T=T,
                        signed=signed,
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


class FastSNNRegNetQuantMSImageNet(nn.Module):
    def __init__(self, model: nn.Module, scales: Dict[str, float], T: int, signed: bool = True):
        super().__init__()
        self.stem = FusedQuantStaticConv2d(model.stem.conv)
        self.s1 = self._convert_stage(model.s1, "model.s1", scales, T, signed=signed)
        self.s2 = self._convert_stage(model.s2, "model.s2", scales, T, signed=signed)
        self.s3 = self._convert_stage(model.s3, "model.s3", scales, T, signed=signed)
        self.s4 = self._convert_stage(model.s4, "model.s4", scales, T, signed=signed)
        self.final_if = FastStaticToSpikes(scales["model.final_conv"], T, signed=signed)
        self.global_pool = model.head.global_pool
        self.drop = model.head.drop
        self.fc = ScaledQuantLinear(model.head.fc, scales["model.final_conv"])

    @staticmethod
    def _convert_stage(stage: nn.Sequential, prefix: str, scales: Dict[str, float], T: int, signed: bool) -> nn.Sequential:
        blocks = []
        for name, block in stage.named_children():
            block_name = "{}.{}".format(prefix, name)
            blocks.append(
                FastSNNPreActBottleneckQuantMSImageNet(
                    block=block,
                    pre_scale=float(scales[block_name + ".pre_activation1"]),
                    conv1_scale=float(scales[block_name + ".conv1"]),
                    conv2_scale=float(scales[block_name + ".conv2"]),
                    T=T,
                    signed=signed,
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
        out = self.s1(out)
        out = self.s2(out)
        out = self.s3(out)
        out = self.s4(out)
        out = self.final_if(out).sum(dim=1)
        out = self.global_pool(out)
        out = self.drop(out)
        return self.fc(out)


class FastSNNBasicBlockQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        input_scale: float,
        conv1_scale: float,
        output_scale: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.conv1 = FastSequenceQuantConvIF(block.conv1, input_scale, conv1_scale, T, signed=signed)
        self.conv2_current = FusedQuantSequenceConv2d(
            module=block.conv2,
            weight_scale=float(conv1_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.shortcut_current = SequenceQuantShortcutCurrent(block.downsample, input_scale, output_scale, T)
        self.out_if = FastIFNode(signed=signed)

    def reset(self):
        self.conv1.reset()
        self.out_if.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        current = self.conv2_current(self.conv1(x_seq)) + self.shortcut_current(x_seq)
        return self.out_if(current)


class FastSNNBottleneckQuantImageNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        input_scale: float,
        conv1_scale: float,
        conv2_scale: float,
        output_scale: float,
        T: int,
        signed: bool = True,
    ):
        super().__init__()
        self.conv1 = FastSequenceQuantConvIF(block.conv1, input_scale, conv1_scale, T, signed=signed)
        self.conv2 = FastSequenceQuantConvIF(block.conv2, conv1_scale, conv2_scale, T, signed=signed)
        self.conv3_current = FusedQuantSequenceConv2d(
            module=block.conv3,
            weight_scale=float(conv2_scale) / float(output_scale),
            bias_scale=1.0 / float(output_scale),
            T=T,
        )
        self.shortcut_current = SequenceQuantShortcutCurrent(block.downsample, input_scale, output_scale, T)
        self.out_if = FastIFNode(signed=signed)

    def reset(self):
        self.conv1.reset()
        self.conv2.reset()
        self.out_if.reset()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        current = self.conv3_current(self.conv2(self.conv1(x_seq))) + self.shortcut_current(x_seq)
        return self.out_if(current)


class FastSNNResNetQuantImageNet(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        scales: Dict[str, float],
        levels: Dict[str, int],
        T: int,
        stem_mode: str = "post_pool_encode",
        maxpool_mode: str = "sum_pool_reencode",
        signed: bool = True,
    ):
        super().__init__()
        stem_mode = normalize_stem_mode(stem_mode)
        if stem_mode == "post_pool_encode":
            self.stem = FastStemPostPoolEncode(
                model.conv1,
                model.maxpool,
                scales["model.conv1"],
                levels["model.conv1"],
                T,
                signed=signed,
            )
        elif stem_mode == "input_repeat":
            self.stem = FastStemInputRepeat(
                model.conv1,
                model.maxpool,
                scales["model.conv1"],
                T,
                maxpool_mode,
                signed=signed,
            )
        else:
            raise ValueError("Unsupported stem_mode: {}".format(stem_mode))
        self.layer1, scale = self._convert_layer(model.layer1, "model.layer1", scales, T, scales["model.conv1"], signed)
        self.layer2, scale = self._convert_layer(model.layer2, "model.layer2", scales, T, scale, signed)
        self.layer3, scale = self._convert_layer(model.layer3, "model.layer3", scales, T, scale, signed)
        self.layer4, scale = self._convert_layer(model.layer4, "model.layer4", scales, T, scale, signed)
        self.avgpool = model.avgpool
        self.fc = ScaledQuantLinear(model.fc, scale)

    @staticmethod
    def _convert_layer(
        layer: nn.Sequential,
        prefix: str,
        scales: Dict[str, float],
        T: int,
        input_scale: float,
        signed: bool,
    ):
        blocks = []
        current_scale = float(input_scale)
        for idx, block in enumerate(layer):
            block_name = "{}.{}".format(prefix, idx)
            output_scale = float(scales[block_name])
            if hasattr(block, "conv3"):
                blocks.append(
                    FastSNNBottleneckQuantImageNet(
                        block=block,
                        input_scale=current_scale,
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        conv2_scale=float(scales[block_name + ".conv2"]),
                        output_scale=output_scale,
                        T=T,
                        signed=signed,
                    )
                )
            else:
                blocks.append(
                    FastSNNBasicBlockQuantImageNet(
                        block=block,
                        input_scale=current_scale,
                        conv1_scale=float(scales[block_name + ".conv1"]),
                        output_scale=output_scale,
                        T=T,
                        signed=signed,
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


def build_imagenet_resnet_fast_snn(
    model: nn.Module,
    meta: dict,
    default_n_levels: int = None,
    stem_mode: str = "post_pool_encode",
    maxpool_mode: str = "sum_pool_reencode",
    signed: bool = True,
    conversion_mode: str = "temporal",
) -> nn.Module:
    grouped_points = [point["name"] for point in meta["points"] if point.get("group_count")]
    if grouped_points:
        raise ValueError(
            "ImageNet Fast-SNN conversion currently supports only scalar activation scales; "
            "group-wise activation scales found at {}".format(grouped_points[:5])
        )
    scales = {point["name"]: _scalar_delta(point) for point in meta["points"]}
    thresholds = {point["name"]: _scalar_threshold(point) for point in meta["points"]}
    point_levels = {point["name"]: _scalar_levels(point) for point in meta["points"]}
    levels = {int(point["n_levels"]) for point in meta["points"]}
    if meta.get("classifier_input_8bit"):
        raise ValueError(
            "ImageNet Fast-SNN conversion does not support classifier_input_8bit=True because it creates a "
            "mixed-level QANN and no longer corresponds to a single-T SNN."
        )
    if len(levels) != 1:
        raise ValueError(
            "All effective activation points must share the same n_levels for ImageNet Fast-SNN conversion; got {}".format(
                sorted(levels)
            )
        )
    T = infer_default_activation_levels(meta, default_n_levels=default_n_levels) - 1
    if T <= 0:
        raise ValueError("Invalid SNN simulation length derived from act_meta")
    if hasattr(model, "model"):
        model = model.model
    conversion_mode = normalize_conversion_mode(conversion_mode)
    if conversion_mode == "temporal":
        from .imagenet_resnet_temporal_snn import TemporalMSNet

        normalize_stem_mode(stem_mode)
        if levels != {T + 1}:
            raise ValueError("temporal conversion requires T = n_levels - 1 at every activation point")
        if any(torch.as_tensor(point.get("zero_point", 0)).ne(0).any() for point in meta["points"]):
            raise ValueError("temporal conversion requires zero activation zero-points")
        is_resnet_ms = (
            isinstance(getattr(model, "conv1", None), QuantModule)
            and hasattr(model, "final_act") and hasattr(model, "maxpool")
        )
        if not (_is_regnet_ms_quant_model(model) or is_resnet_ms):
            raise NotImplementedError("temporal conversion currently supports ResNetMS and RegNetX-MS QuantModels")
        return TemporalMSNet(model, scales, T, signed=signed)
    if conversion_mode == "threshold":
        if _is_regnet_ms_quant_model(model):
            if normalize_stem_mode(stem_mode) != "post_pool_encode":
                raise ValueError("threshold conversion currently supports stem_mode=post_pool_encode for RegNetX-MS")
            return ThresholdSNNRegNetQuantMSImageNet(model, thresholds, T, signed=signed)
        if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "final_act") and hasattr(model, "maxpool"):
            if normalize_stem_mode(stem_mode) != "post_pool_encode":
                raise ValueError("threshold conversion currently supports stem_mode=post_pool_encode for ResNetMS")
            return ThresholdSNNResNetQuantMSImageNet(model, thresholds, T, signed=signed)
        if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "relu"):
            if normalize_stem_mode(stem_mode) != "post_pool_encode":
                raise ValueError("threshold conversion currently supports stem_mode=post_pool_encode for standard ResNet")
            return ThresholdSNNResNetQuantImageNet(model, thresholds, T, signed=signed)
        raise NotImplementedError(
            "ImageNet Fast-SNN threshold conversion currently supports QuantModel ResNet and ResNetMS checkpoints"
        )
    stem_mode = normalize_stem_mode(stem_mode)
    if _is_regnet_ms_quant_model(model):
        if stem_mode != "post_pool_encode":
            raise ValueError("scaled conversion currently supports stem_mode=post_pool_encode for RegNetX-MS")
        return FastSNNRegNetQuantMSImageNet(model, scales, T, signed=signed)
    if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "final_act") and hasattr(model, "maxpool"):
        if stem_mode not in ("post_pool_encode", "input_repeat"):
            raise ValueError("Unsupported stem_mode for ResNetMS: {}".format(stem_mode))
        return FastSNNResNetQuantMSImageNet(model, scales, T, signed=signed)
    if isinstance(getattr(model, "conv1", None), QuantModule) and hasattr(model, "relu"):
        return FastSNNResNetQuantImageNet(
            model,
            scales,
            point_levels,
            T,
            stem_mode=stem_mode,
            maxpool_mode=maxpool_mode,
            signed=signed,
        )
    raise NotImplementedError("ImageNet Fast-SNN conversion currently supports QuantModel ResNet, ResNetMS, and RegNetX-MS checkpoints")
