import os
import sys
import types
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTIMM_ROOT = _PROJECT_ROOT / 'pytorch-image-models'
if _PYTIMM_ROOT.is_dir() and str(_PYTIMM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTIMM_ROOT))

import custom_resnet as _custom_resnet  # noqa: E402


_DECLARED_REGNETXMS_MODEL_NAMES = (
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
)
REGNETXMS_MODEL_NAMES = tuple(
    variant for variant in _DECLARED_REGNETXMS_MODEL_NAMES
    if hasattr(_custom_resnet, variant)
)
REGNETMS_MODEL_NAMES = REGNETXMS_MODEL_NAMES

__all__ = [
    'REGNETMS_MODEL_NAMES',
    'REGNETXMS_MODEL_NAMES',
    'create_regnet_ms_model',
] + list(REGNETXMS_MODEL_NAMES)


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ('state_dict', 'model', 'state_dict_ema'):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break

    state_dict = OrderedDict()
    for key, value in checkpoint.items():
        for prefix in ('module.', 'model.', '_orig_mod.'):
            if key.startswith(prefix):
                key = key[len(prefix):]
        state_dict[key] = value
    return state_dict


def _load_pretrained_state_dict(model, pretrained_path):
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(f'Cannot find pretrained weights at {pretrained_path}')
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    model.load_state_dict(_unwrap_state_dict(checkpoint))


def _set_final_act_quantizer(self, quantizer):
    self.final_conv = nn.Sequential(self.final_conv, quantizer)


def _prepare_lsq_regnet_ms_model(model):
    model.is_lsq_regnet_ms = True
    model.set_final_act_quantizer = types.MethodType(_set_final_act_quantizer, model)
    return model


def create_regnet_ms_model(variant, pretrained=False, pretrained_path=None, **kwargs):
    if variant not in REGNETXMS_MODEL_NAMES:
        supported = ', '.join(REGNETXMS_MODEL_NAMES)
        raise ValueError(f'Unsupported RegNet-MS variant `{variant}`. Supported variants: {supported}')

    create_fn = getattr(_custom_resnet, variant)
    model = create_fn(pretrained=pretrained and not pretrained_path, **kwargs)
    if pretrained_path:
        _load_pretrained_state_dict(model, pretrained_path)
    return _prepare_lsq_regnet_ms_model(model)


def _make_regnet_ms_entrypoint(variant):
    def entrypoint(pretrained=False, pretrained_path=None, **kwargs):
        return create_regnet_ms_model(
            variant,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            **kwargs,
        )

    entrypoint.__name__ = variant
    entrypoint.__doc__ = getattr(_custom_resnet, variant).__doc__
    return entrypoint


for _variant in REGNETXMS_MODEL_NAMES:
    globals()[_variant] = _make_regnet_ms_entrypoint(_variant)
