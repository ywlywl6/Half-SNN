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


__all__ = ['resnet18ms', 'resnet34ms', 'resnet50ms']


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
    self.final_act = nn.Sequential(self.final_act, quantizer)


def _prepare_lsq_ms_model(model):
    model.is_lsq_ms_resnet = True
    model.set_final_act_quantizer = types.MethodType(_set_final_act_quantizer, model)
    return model


def _create_ms_model(fn, pretrained=False, pretrained_path=None, **kwargs):
    model = fn(pretrained=pretrained and not pretrained_path, **kwargs)
    if pretrained_path:
        _load_pretrained_state_dict(model, pretrained_path)
    return _prepare_lsq_ms_model(model)


def resnet18ms(pretrained=False, pretrained_path=None, **kwargs):
    return _create_ms_model(_custom_resnet.resnet18ms, pretrained, pretrained_path, **kwargs)


def resnet34ms(pretrained=False, pretrained_path=None, **kwargs):
    return _create_ms_model(_custom_resnet.resnet34ms, pretrained, pretrained_path, **kwargs)


def resnet50ms(pretrained=False, pretrained_path=None, **kwargs):
    return _create_ms_model(_custom_resnet.resnet50ms, pretrained, pretrained_path, **kwargs)
