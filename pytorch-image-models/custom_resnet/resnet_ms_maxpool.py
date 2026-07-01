import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

from timm.layers import DropPath, LayerType, create_classifier, get_act_layer, get_norm_layer, to_ntuple
from timm.models._builder import build_model_with_cfg
from timm.models._features import feature_take_indices
from timm.models._manipulate import checkpoint_seq
from timm.models._registry import generate_default_cfgs, get_pretrained_cfg, register_model
from timm.models.resnet import ResNet, downsample_avg, downsample_conv, drop_blocks

from .resnet_ms import BasicBlockMS, BottleneckMS, _SOURCE_VARIANTS, _adapt_pretrained, _clone_cfg

__all__ = [
    'BasicBlockMSStemPool',
    'BottleneckMSStemPool',
    'StemPoolResNetMS',
    'resnet18ms_maxpool',
    'resnet34ms_maxpool',
    'resnet50ms_maxpool',
]

_logger = logging.getLogger(__name__)


_PARTIAL_INIT_MODES = {
    'conv_downsample',
    'conv_downsample_fc',
    'conv_downsample_fc_bn_affine',
}


def _apply_pre_activation(act: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # BasicBlockMS / BottleneckMS build act1 with inplace=True, which would mutate
    # the shortcut tensor. Clone here so the residual path still sees the raw input.
    if getattr(act, 'inplace', False):
        x = x.clone()
    return act(x)


def _unwrap_state_dict(checkpoint: object, use_ema: bool) -> OrderedDict:
    if isinstance(checkpoint, dict):
        if use_ema and 'state_dict_ema' in checkpoint:
            state_dict = checkpoint['state_dict_ema']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    state_dict = OrderedDict(state_dict)
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith('module.'):
            key = key[7:]
        cleaned[key] = value
    return cleaned


def _partial_init_flags(init_mode: str) -> Tuple[bool, bool]:
    if init_mode not in _PARTIAL_INIT_MODES:
        raise ValueError(
            f'Unsupported init_mode={init_mode!r}. Expected one of {sorted(_PARTIAL_INIT_MODES)}.')
    return 'fc' in init_mode, 'bn_affine' in init_mode


def _should_load_partial_key(key: str, load_fc: bool, load_bn_affine: bool) -> bool:
    if key == 'conv1.weight' or '.conv' in key or '.downsample.0.weight' in key:
        return True
    if load_fc and key in ('fc.weight', 'fc.bias'):
        return True
    if load_bn_affine and (key.endswith('.weight') or key.endswith('.bias')) and '.bn' in key:
        return True
    return False


def _load_partial_init_checkpoint(
        model: nn.Module,
        checkpoint_path: str,
        init_mode: str,
        use_ema: bool = False,
) -> Dict[str, int]:
    load_fc, load_bn_affine = _partial_init_flags(init_mode)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = _unwrap_state_dict(checkpoint, use_ema=use_ema)
    model_state = model.state_dict()

    filtered = OrderedDict()
    skipped_shape = 0
    skipped_missing = 0
    for key, value in state_dict.items():
        if not _should_load_partial_key(key, load_fc=load_fc, load_bn_affine=load_bn_affine):
            continue
        if key not in model_state:
            skipped_missing += 1
            continue
        if model_state[key].shape != value.shape:
            skipped_shape += 1
            continue
        filtered[key] = value

    incompatible = model.load_state_dict(filtered, strict=False)
    return {
        'loaded_keys': len(filtered),
        'missing_keys': len(incompatible.missing_keys),
        'unexpected_keys': len(incompatible.unexpected_keys),
        'skipped_missing_keys': skipped_missing,
        'skipped_shape_keys': skipped_shape,
    }


def _reset_batch_norm_stats(model: nn.Module) -> int:
    bn_count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            bn_count += 1
    return bn_count


class BasicBlockMSStemPool(BasicBlockMS):
    """BasicBlockMS variant that preserves the pre-activation shortcut input."""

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


class BottleneckMSStemPool(BottleneckMS):
    """BottleneckMS variant that preserves the pre-activation shortcut input."""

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


def make_blocks_stem_pool(
        block_fns: Tuple[Union[
            Type[BasicBlockMS], Type[BottleneckMS], Type[BasicBlockMSStemPool], Type[BottleneckMSStemPool]], ...],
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
    """Create MS-ResNet stages while keeping the first downsampling in stem maxpool."""
    dd = {'device': device, 'dtype': dtype}
    stages = []
    feature_info = []
    net_num_blocks = sum(block_repeats)
    net_block_idx = 0
    net_stride = 4
    dilation = prev_dilation = 1

    for stage_idx, (block_fn, planes, num_blocks, db) in enumerate(
            zip(block_fns, channels, block_repeats, drop_blocks(drop_block_rate))):
        stage_name = f'layer{stage_idx + 1}'
        stride = 1 if stage_idx == 0 else 2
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


class StemPoolResNetMS(ResNet):
    """MS-ResNet-style ResNet with restored stem maxpool and a tail activation."""

    def __init__(
            self,
            block: Union[BasicBlockMS, BottleneckMS, BasicBlockMSStemPool, BottleneckMSStemPool],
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
            init_checkpoint: str = '',
            init_mode: str = 'conv_downsample_fc',
            init_use_ema: bool = False,
            reset_bn_stats: bool = False,
            device=None,
            dtype=None,
    ):
        nn.Module.__init__(self)
        dd = {'device': device, 'dtype': dtype}
        block_args = block_args or dict()
        channels = channels or (64, 128, 256, 512)

        if replace_stem_pool:
            raise ValueError('StemPoolResNetMS restores stem maxpool; replace_stem_pool is unsupported.')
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
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.feature_info = [dict(num_chs=inplanes, reduction=2, module='bn1')]

        block_fns = to_ntuple(len(channels))(block)
        stage_modules, stage_feature_info = make_blocks_stem_pool(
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
        self.partial_init_info = None
        if init_checkpoint:
            self.partial_init_info = _load_partial_init_checkpoint(
                self,
                checkpoint_path=init_checkpoint,
                init_mode=init_mode,
                use_ema=init_use_ema,
            )
            _logger.info(
                'Loaded partial init for %s from %s: mode=%s loaded=%d skipped_missing=%d skipped_shape=%d',
                self.__class__.__name__,
                init_checkpoint,
                init_mode,
                self.partial_init_info['loaded_keys'],
                self.partial_init_info['skipped_missing_keys'],
                self.partial_init_info['skipped_shape_keys'],
            )
        if reset_bn_stats:
            bn_count = _reset_batch_norm_stats(self)
            _logger.info('Reset BN running stats for %s: %d layers', self.__class__.__name__, bn_count)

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
        x = self.maxpool(x)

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


default_cfgs = generate_default_cfgs({
    'resnet18ms_maxpool.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet18ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
    'resnet34ms_maxpool.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet34ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
    'resnet50ms_maxpool.a1_in1k': _clone_cfg(
        get_pretrained_cfg(_SOURCE_VARIANTS['resnet50ms']).to_dict(),
        first_conv='conv1',
        classifier='fc',
    ),
})


def _create_stem_pool_resnet(variant: str, pretrained: bool = False, **kwargs) -> StemPoolResNetMS:
    return build_model_with_cfg(
        StemPoolResNetMS,
        variant,
        pretrained,
        pretrained_filter_fn=_adapt_pretrained,
        **kwargs,
    )


@register_model
def resnet18ms_maxpool(pretrained: bool = False, **kwargs) -> StemPoolResNetMS:
    model_args = dict(block=BasicBlockMSStemPool, layers=(2, 2, 2, 2))
    return _create_stem_pool_resnet('resnet18ms_maxpool', pretrained, **dict(model_args, **kwargs))


@register_model
def resnet34ms_maxpool(pretrained: bool = False, **kwargs) -> StemPoolResNetMS:
    model_args = dict(block=BasicBlockMSStemPool, layers=(3, 4, 6, 3))
    return _create_stem_pool_resnet('resnet34ms_maxpool', pretrained, **dict(model_args, **kwargs))


@register_model
def resnet50ms_maxpool(pretrained: bool = False, **kwargs) -> StemPoolResNetMS:
    model_args = dict(block=BottleneckMSStemPool, layers=(3, 4, 6, 3))
    return _create_stem_pool_resnet('resnet50ms_maxpool', pretrained, **dict(model_args, **kwargs))
