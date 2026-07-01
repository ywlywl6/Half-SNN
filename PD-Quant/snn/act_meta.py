import os
from typing import Any, Dict, List

import torch

from quant.quant_block import BaseQuantBlock
from quant.quant_layer import QuantModule


def _effective_act_points(model) -> List[Dict[str, Any]]:
    points = []
    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            if module.disable_act_quant:
                continue
            kind = 'QuantModule'
        elif isinstance(module, BaseQuantBlock) and hasattr(module, 'act_quantizer'):
            kind = 'BaseQuantBlock'
        else:
            continue
        points.append(
            {
                'name': name,
                'kind': kind,
                'module': module,
                'quantizer': module.act_quantizer,
            }
        )
    return points


def _serialize_value(value):
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.numel() == 1:
        return float(tensor.item())
    return tensor.tolist()


def _tensor_like(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def collect_act_meta(model, arch: str, dataset: str, source_model_ref: str, weight_quantized: bool):
    points = []
    effective_points = _effective_act_points(model)
    global_levels = None

    for point in effective_points:
        quantizer = point['quantizer']
        delta = _serialize_value(quantizer.delta)
        zero_point = _serialize_value(quantizer.zero_point)
        clip_max = _serialize_value(torch.as_tensor(quantizer.delta) * (quantizer.n_levels - 1))
        points.append(
            {
                'name': point['name'],
                'kind': point['kind'],
                'n_levels': int(quantizer.n_levels),
                'group_count': None if getattr(quantizer, 'group_count', None) is None else int(quantizer.group_count),
                'delta': delta,
                'zero_point': zero_point,
                'clip_max': clip_max,
            }
        )
        if global_levels is None:
            global_levels = quantizer.n_levels
        elif global_levels != quantizer.n_levels:
            global_levels = None

    return {
        'format_version': 1,
        'arch': arch,
        'dataset': dataset,
        'source_model_ref': source_model_ref,
        'act_quant_scheme': 'uniform_relu',
        'zero_point': 0,
        'weight_quantized': bool(weight_quantized),
        'global_n_levels': None if global_levels is None else int(global_levels),
        'points': points,
    }


def export_act_meta(model, path: str, arch: str, dataset: str, source_model_ref: str, weight_quantized: bool):
    meta = collect_act_meta(
        model=model,
        arch=arch,
        dataset=dataset,
        source_model_ref=source_model_ref,
        weight_quantized=weight_quantized,
    )
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(meta, path)
    return meta


def load_act_meta(path: str):
    return torch.load(path, map_location='cpu')


def apply_act_meta(model, meta):
    module_map = dict(model.named_modules())
    for point in meta['points']:
        module = module_map[point['name']]
        quantizer = module.act_quantizer
        quantizer.level_count_refactor(point['n_levels'])
        if 'group_count' in point:
            quantizer.set_group_count(point['group_count'])
        device = quantizer.eps.device
        quantizer.delta = _tensor_like(point['delta'], device)
        quantizer.zero_point = _tensor_like(point['zero_point'], device)
        quantizer.set_inited(True)
    return model
