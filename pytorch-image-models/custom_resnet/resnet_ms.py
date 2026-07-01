from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import (
    DropPath,
    LayerType,
    create_aa,
    create_attn,
    create_classifier,
    get_act_layer,
    get_norm_layer,
    to_ntuple,
)
from timm.models._builder import build_model_with_cfg
from timm.models._features import feature_take_indices
from timm.models._manipulate import checkpoint_seq
from timm.models._registry import generate_default_cfgs, get_pretrained_cfg, register_model
from timm.models.resnet import ResNet, downsample_avg, downsample_conv, drop_blocks

__all__ = [
    'BasicBlockMS',
    'BottleneckMS',
    'ShiftedStemResNet',
    'resnet18ms',
    'resnet34ms',
    'resnet50ms',
]

_SOURCE_VARIANTS = {
    'resnet18ms': 'resnet18.a1_in1k',
    'resnet34ms': 'resnet34.a1_in1k',
    'resnet50ms': 'resnet50.a1_in1k',
}


def _clone_cfg(pretrained_cfg: Dict[str, Any], **overrides: Any) -> Dict[str, Any]:
    cfg = dict(pretrained_cfg)
    cfg.pop('hf_hub_id', None)
    cfg.pop('architecture', None)
    cfg.pop('tag', None)
    cfg.update(overrides)
    return cfg


def _make_downsample_identity(conv_weight: torch.Tensor) -> torch.Tensor:
    out_channels, in_channels, _, _ = conv_weight.shape
    weight = torch.zeros_like(conv_weight)
    for i in range(min(out_channels, in_channels)):
        weight[i, i, 0, 0] = 1.
    return weight


def _patch_stage1_downsample(state_dict: Dict[str, torch.Tensor], model: nn.Module) -> Dict[str, torch.Tensor]:
    downsample_prefix = 'layer1.0.downsample'
    weight_key = f'{downsample_prefix}.0.weight'
    if weight_key in state_dict:
        return state_dict

    downsample = model.layer1[0].downsample
    if downsample is None:
        return state_dict

    conv = downsample[0]
    bn = downsample[1]
    conv_ref = state_dict['conv1.weight']
    bn_ref = state_dict['bn1.weight']

    state_dict[weight_key] = _make_downsample_identity(conv.weight).to(dtype=conv_ref.dtype)
    state_dict[f'{downsample_prefix}.1.weight'] = torch.ones_like(bn.weight, dtype=bn_ref.dtype)
    state_dict[f'{downsample_prefix}.1.bias'] = torch.zeros_like(bn.bias, dtype=state_dict['bn1.bias'].dtype)
    state_dict[f'{downsample_prefix}.1.running_mean'] = torch.zeros_like(
        bn.running_mean, dtype=state_dict['bn1.running_mean'].dtype)
    state_dict[f'{downsample_prefix}.1.running_var'] = torch.ones_like(
        bn.running_var, dtype=state_dict['bn1.running_var'].dtype)
    state_dict[f'{downsample_prefix}.1.num_batches_tracked'] = torch.zeros_like(bn.num_batches_tracked)
    return state_dict


def _adapt_pretrained(state_dict: Dict[str, torch.Tensor], model: nn.Module) -> Dict[str, torch.Tensor]:
    state_dict = OrderedDict(state_dict)
    if isinstance(model.layer1[0], BasicBlockMS):
        state_dict = _patch_stage1_downsample(state_dict, model)
    return state_dict


def _apply_pre_activation(act: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Keep the shortcut on the raw input even when the activation layer is inplace.
    if getattr(act, 'inplace', False):
        x = x.clone()
    return act(x)


class BasicBlockMS(nn.Module):
    """Pre-activation basic block with conv-bn block ending."""

    expansion = 1

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            cardinality: int = 1,
            base_width: int = 64,
            reduce_first: int = 1,
            dilation: int = 1,
            first_dilation: Optional[int] = None,
            act_layer: Type[nn.Module] = nn.ReLU,
            norm_layer: Type[nn.Module] = nn.BatchNorm2d,
            attn_layer: Optional[Type[nn.Module]] = None,
            aa_layer: Optional[Type[nn.Module]] = None,
            drop_block: Optional[Type[nn.Module]] = None,
            drop_path: Optional[nn.Module] = None,
            device=None,
            dtype=None,
    ) -> None:
        dd = {'device': device, 'dtype': dtype}
        super().__init__()

        assert cardinality == 1, 'BasicBlockMS only supports cardinality of 1'
        assert base_width == 64, 'BasicBlockMS does not support changing base width'
        first_planes = planes // reduce_first
        outplanes = planes * self.expansion
        first_dilation = first_dilation or dilation
        use_aa = aa_layer is not None and (stride == 2 or first_dilation != dilation)

        self.act1 = act_layer(inplace=True)
        self.conv1 = nn.Conv2d(
            inplanes,
            first_planes,
            kernel_size=3,
            stride=1 if use_aa else stride,
            padding=first_dilation,
            dilation=first_dilation,
            bias=False,
            **dd,
        )
        self.bn1 = norm_layer(first_planes, **dd)
        self.drop_block = drop_block() if drop_block is not None else nn.Identity()
        self.aa = create_aa(aa_layer, channels=first_planes, stride=stride, enable=use_aa, **dd)

        self.act2 = act_layer(inplace=True)
        self.conv2 = nn.Conv2d(
            first_planes,
            outplanes,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
            **dd,
        )
        self.bn2 = norm_layer(outplanes, **dd)

        self.se = create_attn(attn_layer, outplanes, **dd)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.drop_path = drop_path

    def zero_init_last(self) -> None:
        if getattr(self.bn2, 'weight', None) is not None:
            nn.init.zeros_(self.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = _apply_pre_activation(self.act1, x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.drop_block(x)
        x = self.aa(x)

        x = self.act2(x)
        x = self.conv2(x)
        x = self.bn2(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        x += shortcut
        return x


class BottleneckMS(nn.Module):
    """Pre-activation bottleneck with conv-bn block ending."""

    expansion = 4

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            cardinality: int = 1,
            base_width: int = 64,
            reduce_first: int = 1,
            dilation: int = 1,
            first_dilation: Optional[int] = None,
            act_layer: Type[nn.Module] = nn.ReLU,
            norm_layer: Type[nn.Module] = nn.BatchNorm2d,
            attn_layer: Optional[Type[nn.Module]] = None,
            aa_layer: Optional[Type[nn.Module]] = None,
            drop_block: Optional[Type[nn.Module]] = None,
            drop_path: Optional[nn.Module] = None,
            device=None,
            dtype=None,
    ) -> None:
        dd = {'device': device, 'dtype': dtype}
        super().__init__()

        width = int(planes * (base_width / 64)) * cardinality
        first_planes = width // reduce_first
        outplanes = planes * self.expansion
        first_dilation = first_dilation or dilation
        use_aa = aa_layer is not None and (stride == 2 or first_dilation != dilation)

        self.act1 = act_layer(inplace=True)
        self.conv1 = nn.Conv2d(inplanes, first_planes, kernel_size=1, bias=False, **dd)
        self.bn1 = norm_layer(first_planes, **dd)

        self.act2 = act_layer(inplace=True)
        self.conv2 = nn.Conv2d(
            first_planes,
            width,
            kernel_size=3,
            stride=1 if use_aa else stride,
            padding=first_dilation,
            dilation=first_dilation,
            groups=cardinality,
            bias=False,
            **dd,
        )
        self.bn2 = norm_layer(width, **dd)
        self.drop_block = drop_block() if drop_block is not None else nn.Identity()
        self.aa = create_aa(aa_layer, channels=width, stride=stride, enable=use_aa, **dd)

        self.act3 = act_layer(inplace=True)
        self.conv3 = nn.Conv2d(width, outplanes, kernel_size=1, bias=False, **dd)
        self.bn3 = norm_layer(outplanes, **dd)

        self.se = create_attn(attn_layer, outplanes, **dd)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.drop_path = drop_path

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
        x = self.aa(x)

        x = self.act3(x)
        x = self.conv3(x)
        x = self.bn3(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        x += shortcut
        return x


def make_blocks_shifted(
        block_fns: Tuple[Union[Type[BasicBlockMS], Type[BottleneckMS]], ...],
        channels: Tuple[int, ...],
        block_repeats: Tuple[int, ...],
        inplanes: int,
        reduce_first: int = 1,
        output_stride: int = 32,
        down_kernel_size: int = 1,
        avg_down: bool = False,
        drop_block_rate: float = 0.,
        drop_path_rate: float = 0.,
        device=None,
        dtype=None,
        **kwargs,
) -> Tuple[List[Tuple[str, nn.Module]], List[Dict[str, Any]]]:
    """Create ResNet stages with stage-1 downsampling shifted from stem maxpool."""
    dd = {'device': device, 'dtype': dtype}
    stages = []
    feature_info = []
    net_num_blocks = sum(block_repeats)
    net_block_idx = 0
    net_stride = 2
    dilation = prev_dilation = 1

    for stage_idx, (block_fn, planes, num_blocks, db) in enumerate(
            zip(block_fns, channels, block_repeats, drop_blocks(drop_block_rate))):
        stage_name = f'layer{stage_idx + 1}'
        stride = 2
        if net_stride >= output_stride:
            dilation *= stride
            stride = 1
        else:
            net_stride *= stride

        downsample = None
        if stride != 1 or inplanes != planes * block_fn.expansion:
            down_kwargs = dict(
                in_channels=inplanes,
                out_channels=planes * block_fn.expansion,
                kernel_size=down_kernel_size,
                stride=stride,
                dilation=dilation,
                first_dilation=prev_dilation,
                norm_layer=kwargs.get('norm_layer'),
                **dd,
            )
            downsample = downsample_avg(**down_kwargs) if avg_down else downsample_conv(**down_kwargs)

        block_kwargs = dict(reduce_first=reduce_first, dilation=dilation, drop_block=db, **kwargs)
        blocks = []
        for block_idx in range(num_blocks):
            block_downsample = downsample if block_idx == 0 else None
            block_stride = stride if block_idx == 0 else 1
            block_dpr = drop_path_rate * net_block_idx / (net_num_blocks - 1) if net_num_blocks > 1 else 0.
            blocks.append(block_fn(
                inplanes,
                planes,
                block_stride,
                block_downsample,
                first_dilation=prev_dilation,
                drop_path=DropPath(block_dpr) if block_dpr > 0. else None,
                **block_kwargs,
                **dd,
            ))
            prev_dilation = dilation
            inplanes = planes * block_fn.expansion
            net_block_idx += 1

        stages.append((stage_name, nn.Sequential(*blocks)))
        feature_info.append(dict(num_chs=inplanes, reduction=net_stride, module=stage_name))

    return stages, feature_info


class ShiftedStemResNet(ResNet):
    """MS-ResNet-style ResNet with pre-activation blocks and a tail activation."""

    def __init__(
            self,
            block: Union[BasicBlockMS, BottleneckMS],
            layers: Tuple[int, ...],
            num_classes: int = 1000,
            in_chans: int = 3,
            output_stride: int = 32,
            global_pool: str = 'avg',
            cardinality: int = 1,
            base_width: int = 64,
            stem_width: int = 64,
            stem_type: str = '',
            replace_stem_pool: bool = False,
            block_reduce_first: int = 1,
            down_kernel_size: int = 1,
            avg_down: bool = False,
            channels: Optional[Tuple[int, ...]] = (64, 128, 256, 512),
            act_layer: LayerType = nn.ReLU,
            norm_layer: LayerType = nn.BatchNorm2d,
            aa_layer: Optional[Type[nn.Module]] = None,
            drop_rate: float = 0.0,
            drop_path_rate: float = 0.,
            drop_block_rate: float = 0.,
            zero_init_last: bool = True,
            block_args: Optional[Dict[str, Any]] = None,
            device=None,
            dtype=None,
    ):
        nn.Module.__init__(self)
        dd = {'device': device, 'dtype': dtype}
        block_args = block_args or dict()
        channels = channels or (64, 128, 256, 512)

        if replace_stem_pool:
            raise ValueError('ShiftedStemResNet removes stem pooling; replace_stem_pool is unsupported.')
        if output_stride not in (8, 16, 32):
            raise ValueError(f'Unsupported output_stride={output_stride}. Expected one of (8, 16, 32).')

        self.num_classes = num_classes
        self.in_chans = in_chans
        self.drop_rate = drop_rate
        self.grad_checkpointing = False

        act_layer = get_act_layer(act_layer)
        norm_layer = get_norm_layer(norm_layer)

        deep_stem = 'deep' in stem_type
        inplanes = stem_width * 2 if deep_stem else 64
        if deep_stem:
            stem_chs = (stem_width, stem_width)
            if 'tiered' in stem_type:
                stem_chs = (3 * (stem_width // 4), stem_width)
            self.conv1 = nn.Sequential(*[
                nn.Conv2d(in_chans, stem_chs[0], 3, stride=2, padding=1, bias=False, **dd),
                norm_layer(stem_chs[0], **dd),
                nn.Conv2d(stem_chs[0], stem_chs[1], 3, stride=1, padding=1, bias=False, **dd),
                norm_layer(stem_chs[1], **dd),
                nn.Conv2d(stem_chs[1], inplanes, 3, stride=1, padding=1, bias=False, **dd),
            ])
        else:
            self.conv1 = nn.Conv2d(in_chans, inplanes, kernel_size=7, stride=2, padding=3, bias=False, **dd)
        self.bn1 = norm_layer(inplanes, **dd)
        self.act1 = nn.Identity()
        self.maxpool = nn.Identity()
        self.feature_info = [dict(num_chs=inplanes, reduction=2, module='bn1')]

        block_fns = to_ntuple(len(channels))(block)
        stage_modules, stage_feature_info = make_blocks_shifted(
            block_fns,
            channels,
            layers,
            inplanes,
            cardinality=cardinality,
            base_width=base_width,
            output_stride=output_stride,
            reduce_first=block_reduce_first,
            avg_down=avg_down,
            down_kernel_size=down_kernel_size,
            act_layer=act_layer,
            norm_layer=norm_layer,
            aa_layer=aa_layer,
            drop_block_rate=drop_block_rate,
            drop_path_rate=drop_path_rate,
            **block_args,
            **dd,
        )
        for stage in stage_modules:
            self.add_module(*stage)
        self.feature_info.extend(stage_feature_info)

        self.final_act = act_layer(inplace=True)
        self.feature_info[-1] = dict(self.feature_info[-1], module='final_act')

        self.num_features = self.head_hidden_size = channels[-1] * block_fns[-1].expansion
        self.global_pool, self.fc = create_classifier(self.num_features, self.num_classes, pool_type=global_pool, **dd)

        self.init_weights(zero_init_last=zero_init_last)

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
        x = self.conv1(x)
        x = self.bn1(x)
        if feat_idx in take_indices:
            intermediates.append(x)

        layer_names = ('layer1', 'layer2', 'layer3', 'layer4')
        if stop_early:
            layer_names = layer_names[:max_index]
        for n in layer_names:
            feat_idx += 1
            x = getattr(self, n)(x)
            if feat_idx in take_indices and feat_idx < 4:
                intermediates.append(x)

        if not stop_early or max_index == 4:
            x = self.final_act(x)
            if 4 in take_indices:
                intermediates.append(x)

        if intermediates_only:
            return intermediates

        return x, intermediates

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool(x)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq([self.layer1, self.layer2, self.layer3, self.layer4], x, flatten=True)
        else:
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
        x = self.final_act(x)
        return x


def _cfg(url: str = '', **kwargs) -> Dict[str, Any]:
    return {
        'url': url,
        'num_classes': 1000,
        'input_size': (3, 224, 224),
        'pool_size': (7, 7),
        'crop_pct': 0.875,
        'interpolation': 'bilinear',
        'mean': IMAGENET_DEFAULT_MEAN,
        'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'conv1',
        'classifier': 'fc',
        'license': 'apache-2.0',
        **kwargs,
    }


default_cfgs = generate_default_cfgs({
    'resnet18ms.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet18ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
    'resnet34ms.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet34ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
    'resnet50ms.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet50ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
})


def _create_shifted_stem_resnet(variant: str, pretrained: bool = False, **kwargs) -> ShiftedStemResNet:
    return build_model_with_cfg(
        ShiftedStemResNet,
        variant,
        pretrained,
        pretrained_filter_fn=_adapt_pretrained,
        **kwargs,
    )


@register_model
def resnet18ms(pretrained: bool = False, **kwargs) -> ShiftedStemResNet:
    model_args = dict(block=BasicBlockMS, layers=(2, 2, 2, 2))
    return _create_shifted_stem_resnet('resnet18ms', pretrained, **dict(model_args, **kwargs))


@register_model
def resnet34ms(pretrained: bool = False, **kwargs) -> ShiftedStemResNet:
    model_args = dict(block=BasicBlockMS, layers=(3, 4, 6, 3))
    return _create_shifted_stem_resnet('resnet34ms', pretrained, **dict(model_args, **kwargs))


@register_model
def resnet50ms(pretrained: bool = False, **kwargs) -> ShiftedStemResNet:
    model_args = dict(block=BottleneckMS, layers=(3, 4, 6, 3))
    return _create_shifted_stem_resnet('resnet50ms', pretrained, **dict(model_args, **kwargs))
