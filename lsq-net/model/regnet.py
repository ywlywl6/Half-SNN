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

from timm.models import regnet as _timm_regnet  # noqa: E402


REGNETX_MODEL_NAMES = (
    'regnetx_002',
    'regnetx_004',
    'regnetx_004_tv',
    'regnetx_006',
    'regnetx_008',
    'regnetx_016',
    'regnetx_032',
)
REGNET_MODEL_NAMES = REGNETX_MODEL_NAMES

__all__ = ['REGNET_MODEL_NAMES', 'REGNETX_MODEL_NAMES', 'create_regnet_model'] + list(REGNETX_MODEL_NAMES)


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
    state_dict = _timm_regnet._filter_fn(_unwrap_state_dict(checkpoint))
    model.load_state_dict(state_dict)


def _set_final_act_quantizer(self, quantizer):
    self.final_conv = nn.Sequential(self.final_conv, quantizer)


def _prepare_lsq_regnet_model(model):
    model.is_lsq_regnet = True
    model.set_final_act_quantizer = types.MethodType(_set_final_act_quantizer, model)
    return model


def create_regnet_model(variant, pretrained=False, pretrained_path=None, **kwargs):
    if variant not in REGNETX_MODEL_NAMES:
        supported = ', '.join(REGNETX_MODEL_NAMES)
        raise ValueError(f'Unsupported RegNet variant `{variant}`. Supported variants: {supported}')

    create_fn = getattr(_timm_regnet, variant)
    model = create_fn(pretrained=pretrained and not pretrained_path, **kwargs)
    if pretrained_path:
        _load_pretrained_state_dict(model, pretrained_path)
    return _prepare_lsq_regnet_model(model)


def _make_regnet_entrypoint(variant):
    def entrypoint(pretrained=False, pretrained_path=None, **kwargs):
        return create_regnet_model(
            variant,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            **kwargs,
        )

    entrypoint.__name__ = variant
    entrypoint.__doc__ = getattr(_timm_regnet, variant).__doc__
    return entrypoint


for _variant in REGNETX_MODEL_NAMES:
    globals()[_variant] = _make_regnet_entrypoint(_variant)

del _variant
