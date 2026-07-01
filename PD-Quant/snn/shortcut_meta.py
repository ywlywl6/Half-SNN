import math
import os
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


ROUTE_NAME_SDRN = "Spiking Deep Residual Networks"
ROUTE_NAME_IDENTITY1 = "Identity Shortcut = 1"


def _is_identity_shortcut(module: nn.Module) -> bool:
    return isinstance(module, nn.Sequential) and len(module) == 0


def _iter_identity_basic_blocks(model: nn.Module):
    for name, module in model.named_modules():
        if module.__class__.__name__ not in ("BasicBlock", "QuantCifarBasicBlock"):
            continue
        shortcut = getattr(module, "shortcut", None)
        if shortcut is None or _is_identity_shortcut(shortcut):
            yield "model." + name, module


def list_identity_shortcut_block_names(model: nn.Module):
    return [block_name for block_name, _block in _iter_identity_basic_blocks(model)]


def _update_max(store: dict, key: str, x: torch.Tensor):
    value = float(torch.as_tensor(x).detach().max().item())
    store[key] = max(store[key], value)


def _update_hist(store: dict, key: str, x: torch.Tensor, bins: int, max_value: float):
    values = torch.as_tensor(x).detach().float().reshape(-1).cpu()
    store[key + "_count"] += int(values.numel())
    if values.numel() == 0:
        return
    if max_value <= 0:
        store[key + "_hist"][0] += int(values.numel())
        return
    hist = torch.histc(values, bins=bins, min=0.0, max=float(max_value)).to(torch.int64)
    store[key + "_hist"] += hist


def _register_hooks(block_stats: OrderedDict, mode: str, bins: int):
    handles = []

    for block_name, payload in block_stats.items():
        block = payload["module"]

        def pre_hook(_module, inputs, block_name=block_name):
            x = inputs[0]
            stats = block_stats[block_name]
            if mode == "max":
                _update_max(stats, "max_in", x)
            else:
                _update_hist(stats, "max_in", x, bins=bins, max_value=stats["max_in"])

        def relu1_hook(_module, _inputs, output, block_name=block_name):
            stats = block_stats[block_name]
            if mode == "max":
                _update_max(stats, "max_int", output)
            else:
                _update_hist(stats, "max_int", output, bins=bins, max_value=stats["max_int"])

        def relu2_hook(_module, _inputs, output, block_name=block_name):
            stats = block_stats[block_name]
            if mode == "max":
                _update_max(stats, "max_out", output)
            else:
                _update_hist(stats, "max_out", output, bins=bins, max_value=stats["max_out"])

        handles.append(block.register_forward_pre_hook(pre_hook))
        handles.append(block.relu1.register_forward_hook(relu1_hook))
        handles.append(block.relu2.register_forward_hook(relu2_hook))

    return handles


def _run_loader(model: nn.Module, data_loader, device: torch.device, max_batches: int):
    used_batches = []
    with torch.no_grad():
        for batch_idx, (images, _labels) in enumerate(data_loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            used_batches.append(batch_idx)
            model(images.to(device))
    return used_batches


def _estimate_percentile(hist: torch.Tensor, max_value: float, percentile: float) -> float:
    total = int(hist.sum().item())
    if total == 0 or max_value <= 0:
        return 0.0

    rank = max(1, int(math.ceil(total * float(percentile) / 100.0)))
    cumsum = torch.cumsum(hist, dim=0)
    idx = int(torch.searchsorted(cumsum, torch.tensor(rank, dtype=cumsum.dtype)).item())
    idx = max(0, min(idx, hist.numel() - 1))
    bin_width = float(max_value) / hist.numel()
    return float((idx + 1) * bin_width)


@torch.no_grad()
def collect_resnet20_sdrn_shortcut_meta(
    model: nn.Module,
    data_loader,
    device: torch.device,
    percentile: float = 99.9,
    bins: int = 16384,
    max_batches: int = 0,
    source_model_ref: str = "",
):
    if percentile <= 0 or percentile >= 100:
        raise ValueError("percentile must be in (0, 100)")
    if bins <= 0:
        raise ValueError("bins must be positive")

    model = model.to(device).eval()
    block_stats = OrderedDict()
    for block_name, block in _iter_identity_basic_blocks(model):
        block_stats[block_name] = {
            "module": block,
            "max_in": 0.0,
            "max_int": 0.0,
            "max_out": 0.0,
            "max_in_hist": torch.zeros(bins, dtype=torch.int64),
            "max_int_hist": torch.zeros(bins, dtype=torch.int64),
            "max_out_hist": torch.zeros(bins, dtype=torch.int64),
            "max_in_count": 0,
            "max_int_count": 0,
            "max_out_count": 0,
        }

    if not block_stats:
        raise ValueError("No identity BasicBlock shortcut found in the provided model")

    handles = _register_hooks(block_stats, mode="max", bins=bins)
    try:
        used_batches = _run_loader(model, data_loader, device, max_batches=max_batches)
    finally:
        for handle in handles:
            handle.remove()

    handles = _register_hooks(block_stats, mode="hist", bins=bins)
    try:
        _ = _run_loader(model, data_loader, device, max_batches=max_batches)
    finally:
        for handle in handles:
            handle.remove()

    blocks = OrderedDict()
    for block_name, stats in block_stats.items():
        max_in = _estimate_percentile(stats["max_in_hist"], stats["max_in"], percentile)
        max_int = _estimate_percentile(stats["max_int_hist"], stats["max_int"], percentile)
        max_out = _estimate_percentile(stats["max_out_hist"], stats["max_out"], percentile)
        lambda_shortcut = 1.0 if max_out <= 0 else float(max_in) / float(max_out)
        blocks[block_name] = {
            "max_in": float(max_in),
            "max_int": float(max_int),
            "max_out": float(max_out),
            "lambda_shortcut": float(lambda_shortcut),
        }

    return {
        "format_version": 1,
        "route_name": ROUTE_NAME_SDRN,
        "arch": "resnet20",
        "source_model_ref": source_model_ref,
        "percentile": float(percentile),
        "hist_bins": int(bins),
        "used_batches": used_batches,
        "blocks": blocks,
    }


def export_resnet20_sdrn_shortcut_meta(
    model: nn.Module,
    data_loader,
    device: torch.device,
    path: str,
    percentile: float = 99.9,
    bins: int = 16384,
    max_batches: int = 0,
    source_model_ref: str = "",
):
    meta = collect_resnet20_sdrn_shortcut_meta(
        model=model,
        data_loader=data_loader,
        device=device,
        percentile=percentile,
        bins=bins,
        max_batches=max_batches,
        source_model_ref=source_model_ref,
    )
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(meta, path)
    return meta


def load_shortcut_meta(path: str):
    return torch.load(path, map_location="cpu")


def get_identity_shortcut_scales(shortcut_meta: Optional[dict]) -> Dict[str, float]:
    if shortcut_meta is None:
        return {}
    if shortcut_meta.get("route_name") != ROUTE_NAME_SDRN:
        raise ValueError(
            "shortcut_meta route_name must be '{}', got '{}'".format(
                ROUTE_NAME_SDRN, shortcut_meta.get("route_name")
            )
        )
    if shortcut_meta.get("arch") != "resnet20":
        raise ValueError("shortcut_meta currently only supports arch=resnet20")

    result = {}
    for block_name, payload in shortcut_meta.get("blocks", {}).items():
        result[block_name] = float(payload["lambda_shortcut"])
    return result


def summarize_shortcut_meta(shortcut_meta: dict):
    rows = []
    for block_name, payload in shortcut_meta.get("blocks", {}).items():
        rows.append(
            {
                "name": block_name,
                "max_in": float(payload["max_in"]),
                "max_int": float(payload["max_int"]),
                "max_out": float(payload["max_out"]),
                "lambda_shortcut": float(payload["lambda_shortcut"]),
            }
        )
    return rows
