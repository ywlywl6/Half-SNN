import os
from collections import Counter
from typing import Optional, Tuple

import torch
import torch.nn as nn

import hubconf
from quant import QuantModel
from quant.quant_layer import QuantModule, UniformAffineQuantizer

from .act_meta import collect_act_meta


def infer_default_activation_levels(meta: dict, default_n_levels: Optional[int] = None) -> int:
    if default_n_levels is not None:
        return int(default_n_levels)

    global_levels = meta.get("global_n_levels")
    if global_levels is not None:
        return int(global_levels)

    counts = Counter(int(point["n_levels"]) for point in meta["points"])
    if not counts:
        raise ValueError("act_meta does not contain any activation points")
    return int(counts.most_common(1)[0][0])


def _restore_classifier_input_activation_levels(model: QuantModel, n_levels_a: int):
    act_quantizers = []
    for module in model.model.modules():
        if isinstance(module, UniformAffineQuantizer) and module.leaf_param:
            act_quantizers.append(module)
    if len(act_quantizers) >= 2:
        act_quantizers[-2].level_count_refactor(n_levels_a)


def _infer_classifier_input_8bit_from_path(checkpoint_path: str) -> bool:
    norm_path = os.path.normpath(os.path.abspath(checkpoint_path)).lower()
    parts = norm_path.split(os.sep)
    false_markers = ("no_cls8", "nocls8", "without_cls8")
    true_markers = ("cls8",)
    for part in parts:
        if any(marker in part for marker in false_markers):
            return False
    return any(any(marker in part for marker in true_markers) for part in parts)


def _resolve_8bit_head_stem_flags(
    checkpoint: dict,
    checkpoint_path: str,
    disable_8bit_head_stem: Optional[bool],
    classifier_input_8bit: Optional[bool],
) -> Tuple[bool, bool]:
    if disable_8bit_head_stem is None:
        disable_8bit_head_stem = bool(checkpoint.get("disable_8bit_head_stem", False))
    if classifier_input_8bit is None:
        if "classifier_input_8bit" in checkpoint:
            classifier_input_8bit = bool(checkpoint["classifier_input_8bit"])
        else:
            classifier_input_8bit = _infer_classifier_input_8bit_from_path(checkpoint_path)
    return bool(disable_8bit_head_stem), bool(classifier_input_8bit)


def _register_saved_act_deltas(model: QuantModel, state_dict: dict):
    module_map = dict(model.named_modules())
    suffix = ".act_quantizer.delta"
    for key, value in state_dict.items():
        if not key.endswith(suffix):
            continue
        module_name = key[: -len(suffix)]
        module = module_map.get(module_name)
        if module is None or not hasattr(module, "act_quantizer"):
            raise KeyError("Cannot find module for saved activation delta: {}".format(key))
        module.act_quantizer.delta = nn.Parameter(torch.as_tensor(value).detach().clone().float())
        module.act_quantizer.set_inited(True)


def _sync_org_params_from_loaded_state(model: QuantModel):
    for module in model.modules():
        if not isinstance(module, QuantModule):
            continue
        module.org_weight = module.weight.detach().clone()
        if module.bias is None:
            module.org_bias = None
        else:
            module.org_bias = module.bias.detach().clone()


def load_reconstruction_checkpoint(path: str):
    checkpoint = torch.load(path, map_location="cpu")
    checkpoint_type = checkpoint.get("checkpoint_type", "")
    if checkpoint_type != "quant_model_reconstruction":
        raise ValueError(
            "Unsupported checkpoint_type '{}' in {}; expected quant_model_reconstruction".format(
                checkpoint_type, os.path.abspath(path)
            )
        )
    return checkpoint


def build_qann_from_reconstruction_checkpoint(
    checkpoint_path: str,
    device,
    disable_8bit_head_stem: Optional[bool] = None,
    classifier_input_8bit: Optional[bool] = None,
):
    checkpoint = load_reconstruction_checkpoint(checkpoint_path)
    arch = checkpoint["arch"]
    act_levels = int(checkpoint["n_levels_a"])

    weight_quant_params = {"n_bits": int(checkpoint["n_bits_w"]), "channel_wise": True, "scale_method": "mse"}
    act_quant_params = {
        "n_levels": act_levels,
        "channel_wise": False,
        "scale_method": "mse",
        "leaf_param": True,
        "prob": 1.0,
    }

    ann_model = getattr(hubconf, arch)(pretrained=False).to(device)
    qann_model = QuantModel(
        model=ann_model,
        weight_quant_params=weight_quant_params,
        act_quant_params=act_quant_params,
    )
    if checkpoint.get("mobilenetv2_dw_act_per_channel", False):
        if arch != "mobilenetv2":
            raise ValueError("mobilenetv2_dw_act_per_channel checkpoint flag is only valid for mobilenetv2")
        configured = qann_model.set_mobilenetv2_dw_act_per_channel(True)
        if len(configured) == 0:
            raise ValueError("mobilenetv2_dw_act_per_channel checkpoint did not find any DW-adjacent activation points")
    if checkpoint.get("regnetxms_group_act_scale", False):
        qann_model.set_regnetxms_group_act_scale(True)

    disable_8bit_head_stem, classifier_input_8bit = _resolve_8bit_head_stem_flags(
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        disable_8bit_head_stem=disable_8bit_head_stem,
        classifier_input_8bit=classifier_input_8bit,
    )
    if not disable_8bit_head_stem:
        qann_model.set_first_last_layer_to_8bit()
        if not classifier_input_8bit:
            _restore_classifier_input_activation_levels(qann_model, act_levels)
    qann_model.disable_network_output_quantization()

    _register_saved_act_deltas(qann_model, checkpoint["state_dict"])
    qann_model.to(device)
    qann_model.load_state_dict(checkpoint["state_dict"], strict=True)
    _sync_org_params_from_loaded_state(qann_model)
    qann_model.set_quant_state(weight_quant=not checkpoint["disable_weight_quant"], act_quant=True)
    qann_model.eval()

    meta = collect_act_meta(
        model=qann_model,
        arch=arch,
        dataset="imagenet",
        source_model_ref=os.path.abspath(checkpoint_path),
        weight_quantized=not checkpoint["disable_weight_quant"],
    )
    meta["reconstruction_checkpoint"] = os.path.abspath(checkpoint_path)
    meta["default_n_levels"] = act_levels
    meta["disable_8bit_head_stem"] = disable_8bit_head_stem
    meta["classifier_input_8bit"] = classifier_input_8bit
    return qann_model, meta, checkpoint


def try_load_source_ann_from_reconstruction_checkpoint(checkpoint: dict, override_path: str = ""):
    candidate = override_path or checkpoint.get("source_model_ref", "")
    if not candidate or not os.path.exists(candidate):
        return None, ""
    ann_model = getattr(hubconf, checkpoint["arch"])(pretrained=False)
    source_checkpoint = torch.load(candidate, map_location="cpu")
    state_dict = source_checkpoint.get("state_dict", source_checkpoint.get("model", source_checkpoint))
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    ann_model.load_state_dict(state_dict)
    ann_model.eval()
    return ann_model, candidate
