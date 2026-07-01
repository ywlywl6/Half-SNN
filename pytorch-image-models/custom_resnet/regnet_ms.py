import math
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

from timm.layers import (
    ClassifierHead,
    ConvNormAct,
    DropPath,
    SEModule,
    create_conv2d,
    get_act_layer,
    get_norm_layer,
)
from timm.models._builder import build_model_with_cfg
from timm.models._features import feature_take_indices
from timm.models._manipulate import named_apply
from timm.models._registry import generate_default_cfgs, get_pretrained_cfg, register_model
from timm.models.regnet import (
    RegNet,
    RegNetCfg,
    RegStage,
    create_shortcut,
    model_cfgs as _REGNET_MODEL_CFGS,
)

__all__ = [
    'RegNetBottleneckMS',
    'RegNetMS',
    'regnetxms_002',
    'regnetxms_004',
    'regnetxms_004_tv',
    'regnetxms_006',
    'regnetxms_008',
    'regnetxms_016',
    'regnetxms_032',
    'regnetxms_040',
    'regnetxms_064',
    'regnetxms_080',
    'regnetxms_120',
    'regnetxms_160',
    'regnetxms_320',
]

_REGNETX_SOURCE_VARIANTS = (
    'regnetx_002',
    'regnetx_004',
    'regnetx_004_tv',
    'regnetx_006',
    'regnetx_008',
    'regnetx_016',
    'regnetx_032',
    'regnetx_040',
    'regnetx_064',
    'regnetx_080',
    'regnetx_120',
    'regnetx_160',
    'regnetx_320',
)

_SOURCE_VARIANTS = {
    name.replace('regnetx_', 'regnetxms_', 1): name
    for name in _REGNETX_SOURCE_VARIANTS
}

model_cfgs = {
    name.replace('regnetx_', 'regnetxms_', 1): deepcopy(_REGNET_MODEL_CFGS[name])
    for name in _REGNETX_SOURCE_VARIANTS
}


def _clone_untrained_cfg(source_variant: str, **overrides: Any) -> Dict[str, Any]:
    cfg = get_pretrained_cfg(source_variant).to_dict()
    cfg.pop('architecture', None)
    cfg.pop('tag', None)
    cfg.pop('hf_hub_id', None)
    cfg.pop('hf_hub_filename', None)
    cfg.pop('file', None)
    cfg.pop('state_dict', None)
    cfg.pop('source', None)
    cfg['url'] = ''
    cfg.update(overrides)
    return cfg


def _make_act(act_layer: Type[nn.Module], inplace: bool = False) -> nn.Module:
    try:
        return act_layer(inplace=inplace)
    except TypeError:
        return act_layer()


def _apply_pre_activation(act: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Preserve the raw residual path when the pre-activation is inplace.
    if getattr(act, 'inplace', False):
        x = x.clone()
    return act(x)


class RegNetBottleneckMS(nn.Module):
    """RegNet bottleneck with shifted pre-activations and a raw-input shortcut."""

    def __init__(
            self,
            in_chs: int,
            out_chs: int,
            stride: int = 1,
            dilation: Tuple[int, int] = (1, 1),
            bottle_ratio: float = 1,
            group_size: int = 1,
            se_ratio: float = 0.,
            downsample: str = 'conv1x1',
            linear_out: bool = False,
            act_layer: Union[str, Type[nn.Module]] = nn.ReLU,
            norm_layer: Union[str, Type[nn.Module]] = nn.BatchNorm2d,
            drop_block: Optional[Type[nn.Module]] = None,
            drop_path_rate: float = 0.,
            device=None,
            dtype=None,
    ):
        dd = {'device': device, 'dtype': dtype}
        super().__init__()
        act_layer = get_act_layer(act_layer)
        norm_layer = get_norm_layer(norm_layer)
        bottleneck_chs = int(round(out_chs * bottle_ratio))
        groups = bottleneck_chs // group_size

        self.act1 = _make_act(act_layer, inplace=True)
        self.conv1 = create_conv2d(in_chs, bottleneck_chs, kernel_size=1, bias=False, **dd)
        self.bn1 = norm_layer(bottleneck_chs, **dd)

        self.act2 = _make_act(act_layer, inplace=True)
        self.conv2 = create_conv2d(
            bottleneck_chs,
            bottleneck_chs,
            kernel_size=3,
            stride=stride,
            dilation=dilation[0],
            groups=groups,
            bias=False,
            **dd,
        )
        self.bn2 = norm_layer(bottleneck_chs, **dd)
        self.drop_block = drop_block() if drop_block is not None else nn.Identity()

        self.act3 = nn.Identity() if linear_out else _make_act(act_layer, inplace=True)
        if se_ratio:
            se_channels = int(round(in_chs * se_ratio))
            self.se = SEModule(bottleneck_chs, rd_channels=se_channels, act_layer=act_layer, **dd)
        else:
            self.se = nn.Identity()
        self.conv3 = create_conv2d(bottleneck_chs, out_chs, kernel_size=1, bias=False, **dd)
        self.bn3 = norm_layer(out_chs, **dd)

        self.downsample = create_shortcut(
            downsample,
            in_chs,
            out_chs,
            kernel_size=1,
            stride=stride,
            dilation=dilation,
            norm_layer=norm_layer,
            **dd,
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def zero_init_last(self) -> None:
        if getattr(self.bn3, 'weight', None) is not None:
            nn.init.zeros_(self.bn3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = _apply_pre_activation(self.act1, x)
        x = self.conv1(x)
        x = self.bn1(x)

        x = self.act2(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.drop_block(x)

        x = self.act3(x)
        x = self.se(x)
        x = self.conv3(x)
        x = self.bn3(x)

        if self.downsample is not None:
            x = self.drop_path(x) + self.downsample(shortcut)
        return x


class RegNetMS(RegNet):
    """RegNet-X with MS residual activation placement."""

    def __init__(
            self,
            cfg: RegNetCfg,
            in_chans: int = 3,
            num_classes: int = 1000,
            output_stride: int = 32,
            global_pool: str = 'avg',
            drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            zero_init_last: bool = True,
            device=None,
            dtype=None,
            **kwargs,
    ):
        nn.Module.__init__(self)
        dd = {'device': device, 'dtype': dtype}
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.drop_rate = drop_rate
        assert output_stride in (8, 16, 32)
        cfg = replace(cfg, **kwargs)

        stem_width = cfg.stem_width
        na_args = dict(act_layer=cfg.act_layer, norm_layer=cfg.norm_layer)
        self.stem = ConvNormAct(
            in_chans,
            stem_width,
            kernel_size=3,
            stride=2,
            apply_act=False,
            **na_args,
            **dd,
        )
        self.feature_info = [dict(num_chs=stem_width, reduction=2, module='stem')]

        prev_width = stem_width
        curr_stride = 2
        per_stage_args, common_args = self._get_stage_args(
            cfg,
            output_stride=output_stride,
            drop_path_rate=drop_path_rate,
        )
        assert len(per_stage_args) == 4
        for i, stage_args in enumerate(per_stage_args):
            stage_name = 's{}'.format(i + 1)
            self.add_module(
                stage_name,
                RegStage(
                    in_chs=prev_width,
                    block_fn=RegNetBottleneckMS,
                    **stage_args,
                    **common_args,
                    **dd,
                )
            )
            prev_width = stage_args['out_chs']
            curr_stride *= stage_args['stride']
            self.feature_info += [dict(num_chs=prev_width, reduction=curr_stride, module=stage_name)]

        self.final_conv = get_act_layer(cfg.act_layer)()
        self.feature_info[-1] = dict(self.feature_info[-1], module='final_conv')
        self.num_features = prev_width
        self.head_hidden_size = self.num_features
        self.head = ClassifierHead(
            in_features=self.num_features,
            num_classes=num_classes,
            pool_type=global_pool,
            drop_rate=drop_rate,
            **dd,
        )

        named_apply(partial(_init_weights, zero_init_last=zero_init_last), self)

    def forward_intermediates(
            self,
            x: torch.Tensor,
            indices: Optional[Union[int, List[int]]] = None,
            norm: bool = False,
            stop_early: bool = False,
            output_fmt: str = 'NCHW',
            intermediates_only: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        assert output_fmt in ('NCHW',), 'Output shape must be NCHW.'
        intermediates = []
        take_indices, max_index = feature_take_indices(5, indices)

        feat_idx = 0
        x = self.stem(x)
        if feat_idx in take_indices:
            intermediates.append(x)

        layer_names = ('s1', 's2', 's3', 's4')
        if stop_early:
            layer_names = layer_names[:max_index]
        for n in layer_names:
            feat_idx += 1
            x = getattr(self, n)(x)
            if feat_idx in take_indices and feat_idx < 4:
                intermediates.append(x)

        if not stop_early or max_index == 4:
            x = self.final_conv(x)
            if 4 in take_indices:
                intermediates.append(x)

        if intermediates_only:
            return intermediates

        return x, intermediates


def _init_weights(module: nn.Module, name: str = '', zero_init_last: bool = False) -> None:
    if isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out //= module.groups
        module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif zero_init_last and hasattr(module, 'zero_init_last'):
        module.zero_init_last()


def _create_regnetms(variant: str, pretrained: bool = False, **kwargs) -> RegNetMS:
    return build_model_with_cfg(
        RegNetMS,
        variant,
        pretrained,
        model_cfg=model_cfgs[variant],
        **kwargs,
    )


default_cfgs = generate_default_cfgs({
    f'{variant}.untrained': _clone_untrained_cfg(
        _SOURCE_VARIANTS[variant],
        first_conv='stem.conv',
        classifier='head.fc',
    )
    for variant in _SOURCE_VARIANTS
})


@register_model
def regnetxms_002(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-200MF-MS"""
    return _create_regnetms('regnetxms_002', pretrained, **kwargs)


@register_model
def regnetxms_004(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-400MF-MS"""
    return _create_regnetms('regnetxms_004', pretrained, **kwargs)


@register_model
def regnetxms_004_tv(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-400MF-MS w/ torchvision group rounding"""
    return _create_regnetms('regnetxms_004_tv', pretrained, **kwargs)


@register_model
def regnetxms_006(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-600MF-MS"""
    return _create_regnetms('regnetxms_006', pretrained, **kwargs)


@register_model
def regnetxms_008(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-800MF-MS"""
    return _create_regnetms('regnetxms_008', pretrained, **kwargs)


@register_model
def regnetxms_016(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-1.6GF-MS"""
    return _create_regnetms('regnetxms_016', pretrained, **kwargs)


@register_model
def regnetxms_032(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-3.2GF-MS"""
    return _create_regnetms('regnetxms_032', pretrained, **kwargs)


@register_model
def regnetxms_040(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-4.0GF-MS"""
    return _create_regnetms('regnetxms_040', pretrained, **kwargs)


@register_model
def regnetxms_064(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-6.4GF-MS"""
    return _create_regnetms('regnetxms_064', pretrained, **kwargs)


@register_model
def regnetxms_080(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-8.0GF-MS"""
    return _create_regnetms('regnetxms_080', pretrained, **kwargs)


@register_model
def regnetxms_120(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-12GF-MS"""
    return _create_regnetms('regnetxms_120', pretrained, **kwargs)


@register_model
def regnetxms_160(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-16GF-MS"""
    return _create_regnetms('regnetxms_160', pretrained, **kwargs)


@register_model
def regnetxms_320(pretrained: bool = False, **kwargs) -> RegNetMS:
    """RegNetX-32GF-MS"""
    return _create_regnetms('regnetxms_320', pretrained, **kwargs)
