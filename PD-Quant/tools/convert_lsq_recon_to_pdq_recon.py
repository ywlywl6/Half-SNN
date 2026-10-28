"""Convert lsq-net reconstruction checkpoints to PD-Quant reconstruction checkpoints.

Usage docs: README_full.md (Main Workflows)
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
PDQ_ROOT = REPO_ROOT / "PD-Quant"
if str(PDQ_ROOT) not in sys.path:
    sys.path.insert(0, str(PDQ_ROOT))

import hubconf  # noqa: E402
from quant import QuantModel, QuantModule  # noqa: E402


def _load_checkpoint(path: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Expected an lsq-net reconstruction checkpoint with a state_dict")
    if checkpoint.get("checkpoint_type") != "lsq_quant_model_reconstruction":
        raise ValueError(
            "Unsupported checkpoint_type {!r}; expected lsq_quant_model_reconstruction".format(
                checkpoint.get("checkpoint_type")
            )
        )
    return checkpoint


def _strip_lsq_quantizer_state(state_dict: dict) -> dict:
    filtered = {}
    for key, value in state_dict.items():
        if ".quan_w_fn." in key or ".quan_a_fn." in key:
            continue
        if key.startswith("final_act.") and (
            key.endswith(".s") or key.endswith(".act_alpha") or key.endswith(".initialized")
        ):
            continue
        if key.startswith("final_conv.") and (
            key.endswith(".s") or key.endswith(".act_alpha") or key.endswith(".initialized")
        ):
            continue
        filtered[key] = value
    return filtered


def _load_lsq_base_model(arch: str, lsq_state_dict: dict) -> nn.Module:
    model = getattr(hubconf, arch)(pretrained=False)
    missing, unexpected = model.load_state_dict(_strip_lsq_quantizer_state(lsq_state_dict), strict=False)
    unexpected = [key for key in unexpected if ".quan_" not in key]
    missing = [key for key in missing if not key.startswith("final_act.")]
    if missing or unexpected:
        raise RuntimeError(
            "Failed to load lsq-net weights into {}: missing={}, unexpected={}".format(
                arch, missing[:20], unexpected[:20]
            )
        )
    return model


def _sync_org_params_from_loaded_state(model: QuantModel):
    for module in model.modules():
        if not isinstance(module, QuantModule):
            continue
        module.org_weight = module.weight.detach().clone()
        module.org_bias = None if module.bias is None else module.bias.detach().clone()


def _positive_scalar(value, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().clone().float().reshape(-1)
    if tensor.numel() != 1:
        raise ValueError("{} must be scalar; got shape {}".format(name, tuple(tensor.shape)))
    if not torch.isfinite(tensor).all() or float(tensor.item()) <= 0:
        raise ValueError("{} must be finite and positive; got {}".format(name, float(tensor.item())))
    return tensor.reshape(())


def _activation_delta_and_consumer_divisor(scale: torch.Tensor, mode: str, n_levels: int):
    mode = (mode or "").lower()
    if mode == "trs":
        # Match the effective scale used by lsq-net's TrsQuan._scale().
        effective_scale = scale + 1e-6
        return effective_scale / float(n_levels), effective_scale
    if mode == "lsq":
        return scale, torch.ones_like(scale)
    if mode in {"fast_snn", "fast-snn"}:
        if int(n_levels) < 2:
            raise ValueError("Fast-SNN activation levels must be at least 2; got {}".format(n_levels))
        # Match the effective alpha used by lsq-net's FastSnnActQuan._alpha().
        effective_scale = scale + 1e-6
        return effective_scale / float(n_levels - 1), torch.ones_like(scale)
    raise ValueError("Unsupported activation quantizer mode {!r}; expected trs, lsq, or fast_snn".format(mode))


def _register_activation_delta(module_map: dict, module_name: str, delta: torch.Tensor):
    module = module_map.get(module_name)
    if module is None or not hasattr(module, "act_quantizer"):
        raise KeyError("Cannot find PD-Quant activation point {}".format(module_name))
    module.act_quantizer.delta = nn.Parameter(delta.detach().clone().float())
    module.act_quantizer.zero_point = torch.as_tensor(0.0)
    module.act_quantizer.set_inited(True)


def _divide_consumer_weight(module_map: dict, module_name: str, divisor: torch.Tensor):
    divisor_value = float(divisor.item())
    if divisor_value == 1.0:
        return
    module = module_map.get(module_name)
    if module is None or not isinstance(module, QuantModule):
        raise KeyError("Cannot find PD-Quant consumer module {}".format(module_name))
    module.weight.data.div_(divisor_value)


def _map_block_activation(module_name: str):
    parts = module_name.split(".")
    if len(parts) != 3 or not parts[2].startswith("conv"):
        return None

    block_name = ".".join(parts[:2])
    conv_name = parts[2]
    if parts[0].startswith("layer"):
        block_prefix = "model.{}".format(block_name)
    elif parts[0] in {"s1", "s2", "s3", "s4"} and parts[1].startswith("b"):
        block_prefix = "model.{}".format(block_name)
    else:
        return None

    if conv_name == "conv1":
        return "{}.pre_activation1".format(block_prefix), "{}.conv1".format(block_prefix)
    if conv_name == "conv2":
        return "{}.conv1".format(block_prefix), "{}.conv2".format(block_prefix)
    if conv_name == "conv3":
        return "{}.conv2".format(block_prefix), "{}.conv3".format(block_prefix)
    return None


def _map_final_activation(lsq_state_dict: dict):
    for scale_name in ("s", "act_alpha"):
        final_act_key = "final_act.1.{}".format(scale_name)
        if final_act_key in lsq_state_dict:
            return final_act_key, "model.final_act", "model.fc"
        final_conv_key = "final_conv.1.{}".format(scale_name)
        if final_conv_key in lsq_state_dict:
            return final_conv_key, "model.final_conv", "model.head.fc"
    raise KeyError("Cannot find final activation scale final_act.1.{s,act_alpha} or final_conv.1.{s,act_alpha}")


def _iter_activation_scale_keys(lsq_state_dict: dict):
    suffixes = (".quan_a_fn.s", ".quan_a_fn.act_alpha")
    for key in sorted(lsq_state_dict):
        for suffix in suffixes:
            if key.endswith(suffix):
                yield key, key[: -len(suffix)]
                break


def _transfer_activation_scales(qmodel: QuantModel, lsq_state_dict: dict, mode: str, n_levels: int):
    module_map = dict(qmodel.named_modules())
    transferred = []

    for key, source_module in _iter_activation_scale_keys(lsq_state_dict):
        mapped = _map_block_activation(source_module)
        if mapped is None:
            continue
        target_point, consumer_module = mapped
        scale = _positive_scalar(lsq_state_dict[key], key)
        delta, divisor = _activation_delta_and_consumer_divisor(scale, mode=mode, n_levels=n_levels)
        _register_activation_delta(module_map, target_point, delta)
        _divide_consumer_weight(module_map, consumer_module, divisor)
        transferred.append((key, target_point, consumer_module, float(delta.item()), float(divisor.item())))

    final_key, final_target, final_consumer = _map_final_activation(lsq_state_dict)
    final_scale = _positive_scalar(lsq_state_dict[final_key], final_key)
    final_delta, final_divisor = _activation_delta_and_consumer_divisor(final_scale, mode=mode, n_levels=n_levels)
    _register_activation_delta(module_map, final_target, final_delta)
    _divide_consumer_weight(module_map, final_consumer, final_divisor)
    transferred.append((final_key, final_target, final_consumer, float(final_delta.item()), float(final_divisor.item())))

    if not transferred:
        raise RuntimeError("No activation scales were transferred")
    return transferred


def convert_lsq_recon_to_pdq_recon(input_path: str, output_path: str):
    checkpoint = _load_checkpoint(input_path)
    arch = checkpoint["arch"]
    n_levels_a = int(checkpoint["n_levels_a"])
    quan_cfg = checkpoint.get("quan", {})
    act_mode = str(quan_cfg.get("act", {}).get("mode", "")).lower()
    weight_bits = checkpoint.get("n_bits_w")
    if weight_bits not in (None, 32):
        raise ValueError(
            "This converter currently supports only W32/unquantized lsq-net checkpoints; got n_bits_w={}".format(
                weight_bits
            )
        )

    base_model = _load_lsq_base_model(arch, checkpoint["state_dict"])
    qmodel = QuantModel(
        model=base_model,
        weight_quant_params={"n_bits": 8, "channel_wise": True, "scale_method": "mse"},
        act_quant_params={
            "n_levels": n_levels_a,
            "channel_wise": False,
            "scale_method": "mse",
            "leaf_param": True,
            "prob": 1.0,
        },
    )
    qmodel.disable_network_output_quantization()
    transferred = _transfer_activation_scales(qmodel, checkpoint["state_dict"], mode=act_mode, n_levels=n_levels_a)
    _sync_org_params_from_loaded_state(qmodel)
    qmodel.set_quant_state(weight_quant=False, act_quant=True)
    qmodel.eval()

    converted = {
        "format_version": 1,
        "checkpoint_type": "quant_model_reconstruction",
        "arch": arch,
        "source_model_ref": os.path.abspath(input_path),
        "disable_8bit_head_stem": True,
        "classifier_input_8bit": False,
        "disable_weight_quant": True,
        "act_only_reconstruction": False,
        "fp_soft_adaround": False,
        "n_bits_w": 8,
        "n_levels_a": n_levels_a,
        "state_dict": qmodel.state_dict(),
        "source_checkpoint_type": checkpoint.get("checkpoint_type"),
        "source_epoch": checkpoint.get("epoch"),
        "source_metrics": checkpoint.get("metrics", {}),
        "source_quan": quan_cfg,
        "source_weight_precision": "w32",
        "regnetxms_group_act_scale": bool(quan_cfg.get("act", {}).get("per_group", False)),
        "activation_scale_transfer": [
            {
                "source": source,
                "target_point": target,
                "consumer": consumer,
                "pdq_delta": delta,
                "consumer_weight_divisor": divisor,
            }
            for source, target, consumer, delta, divisor in transferred
        ],
    }

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(converted, output_path)
    return output_path, converted


def main():
    parser = argparse.ArgumentParser(
        description="Convert an lsq-net reconstruction checkpoint to PD-Quant reconstruction format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="lsq-net *_best_recon.pt checkpoint")
    parser.add_argument("--output", required=True, help="output PD-Quant reconstruction checkpoint path")
    args = parser.parse_args()

    output_path, converted = convert_lsq_recon_to_pdq_recon(args.input, args.output)
    print("Saved converted PD-Quant reconstruction checkpoint: {}".format(output_path))
    print(
        "arch={} n_levels_a={} transferred_activation_scales={}".format(
            converted["arch"],
            converted["n_levels_a"],
            len(converted["activation_scale_transfer"]),
        )
    )


if __name__ == "__main__":
    main()
