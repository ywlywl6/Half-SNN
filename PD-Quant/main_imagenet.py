import argparse
import atexit
import copy
import os
import random
import time

import hubconf  # noqa: F401
import numpy as np
import torch
import torch.nn as nn

from data.imagenet import build_imagenet_data
from quant import (
    BaseQuantBlock,
    QuantModel,
    QuantModule,
    block_reconstruction,
    layer_reconstruction,
    set_act_quantize_params,
    set_weight_quantize_params,
)
from quant.quant_layer import UniformAffineQuantizer


SCRIPT_START_TIME = time.perf_counter()


def _format_total_elapsed(seconds: float) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours >= 1:
        return "{:02d}:{:02d}:{:05.2f}".format(int(hours), int(minutes), secs)
    return "{:02d}:{:05.2f}".format(int(minutes), secs)


def _print_total_runtime():
    elapsed = time.perf_counter() - SCRIPT_START_TIME
    print("Total runtime: {}".format(_format_total_elapsed(elapsed)))


atexit.register(_print_total_runtime)


def seed_all(seed=1029):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class AverageMeter(object):
    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = min(max(topk), output.size(1))
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            kk = min(k, output.size(1))
            correct_k = correct[:kk].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


@torch.no_grad()
def validate_model(val_loader, model, device=None, print_freq=100, label="Test", max_batches=0):
    if device is None:
        device = next(model.parameters()).device
    else:
        model.to(device)
    batch_time = AverageMeter("Time", ":6.3f")
    top1 = AverageMeter("Acc@1", ":6.2f")
    top5 = AverageMeter("Acc@5", ":6.2f")
    num_batches = len(val_loader) if max_batches <= 0 else min(len(val_loader), max_batches)
    progress = ProgressMeter(num_batches, [batch_time, top1, top5], prefix=label + ": ")

    model.eval()

    end = time.time()
    for i, (images, target) in enumerate(val_loader):
        if max_batches > 0 and i >= max_batches:
            break
        images = images.to(device)
        target = target.to(device)

        output = model(images)
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0:
            progress.display(i)

    print("{} * Acc@1 {:.3f} Acc@5 {:.3f}".format(label, top1.avg, top5.avg))
    return float(top1.avg), float(top5.avg)


@torch.no_grad()
def validate_tensor_data(images, targets, model, batch_size: int, device=None, print_freq=100, label="Test"):
    if device is None:
        device = next(model.parameters()).device
    else:
        model.to(device)
    batch_time = AverageMeter("Time", ":6.3f")
    top1 = AverageMeter("Acc@1", ":6.2f")
    top5 = AverageMeter("Acc@5", ":6.2f")
    num_batches = max(1, (images.size(0) + batch_size - 1) // batch_size)
    progress = ProgressMeter(num_batches, [batch_time, top1, top5], prefix=label + ": ")

    model.eval()

    end = time.time()
    for i, start in enumerate(range(0, images.size(0), batch_size)):
        end_idx = min(start + batch_size, images.size(0))
        cur_images = images[start:end_idx].to(device)
        cur_targets = targets[start:end_idx].to(device)

        output = model(cur_images)
        acc1, acc5 = accuracy(output, cur_targets, topk=(1, 5))
        top1.update(acc1[0], cur_images.size(0))
        top5.update(acc5[0], cur_images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0:
            progress.display(i)

    print("{} * Acc@1 {:.3f} Acc@5 {:.3f}".format(label, top1.avg, top5.avg))
    return float(top1.avg), float(top5.avg)


def get_train_samples(train_loader, num_samples):
    train_data, target = [], []
    for batch in train_loader:
        train_data.append(batch[0])
        target.append(batch[1])
        if len(train_data) * batch[0].size(0) >= num_samples:
            break
    return torch.cat(train_data, dim=0)[:num_samples], torch.cat(target, dim=0)[:num_samples]


def get_effective_activation_levels(args) -> int:
    if args.n_levels_a is not None:
        return args.n_levels_a
    return 2 ** args.n_bits_a


def format_activation_precision(args) -> str:
    if args.n_levels_a is not None:
        return "A{}-level".format(args.n_levels_a)
    return "A{}bit".format(args.n_bits_a)


def get_activation_tag(args) -> str:
    if args.n_levels_a is not None:
        return "a{}".format(args.n_levels_a)
    return "a{}bit".format(args.n_bits_a)


def use_fp_soft_adaround(args) -> bool:
    return args.disable_weight_quant and not args.act_only_reconstruction


def get_weight_tag(args) -> str:
    if use_fp_soft_adaround(args):
        return "fpsoftw{}".format(args.n_bits_w)
    if args.disable_weight_quant:
        return "w32"
    return "w{}".format(args.n_bits_w)


def resolve_recon_checkpoint_path(args) -> str:
    requested_path = args.save_recon_checkpoint
    if not requested_path:
        return ""
    lowered = requested_path.lower()
    if lowered.endswith(".pt") or lowered.endswith(".pth") or lowered.endswith(".pth.tar"):
        return requested_path
    filename = "{}_{}_{}_recon.pt".format(args.arch, get_weight_tag(args), get_activation_tag(args))
    return os.path.join(requested_path, filename)


def save_reconstruction_checkpoint(model: QuantModel, path: str, args, source_model_ref: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "checkpoint_type": "quant_model_reconstruction",
        "arch": args.arch,
        "source_model_ref": source_model_ref,
        "disable_8bit_head_stem": bool(args.disable_8bit_head_stem),
        "classifier_input_8bit": bool(args.classifier_input_8bit),
        "disable_weight_quant": bool(args.disable_weight_quant),
        "act_only_reconstruction": bool(args.act_only_reconstruction),
        "fp_soft_adaround": bool(use_fp_soft_adaround(args)),
        "regnetxms_group_act_scale": bool(args.regnetxms_group_act_scale),
        "mobilenetv2_dw_act_per_channel": bool(args.mobilenetv2_dw_act_per_channel),
        "n_bits_w": int(args.n_bits_w),
        "n_levels_a": int(get_effective_activation_levels(args)),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path)
    return checkpoint


def restore_classifier_input_activation_levels(model: QuantModel, n_levels_a: int):
    act_quantizers = []
    for module in model.model.modules():
        if isinstance(module, UniformAffineQuantizer) and module.leaf_param:
            act_quantizers.append(module)
    if len(act_quantizers) >= 2:
        act_quantizers[-2].level_count_refactor(n_levels_a)


def has_effective_act_quant(module: nn.Module):
    if isinstance(module, QuantModule):
        return not module.disable_act_quant
    if isinstance(module, BaseQuantBlock) and hasattr(module, "act_quantizer"):
        return True
    for submodule in module.modules():
        if submodule is module:
            continue
        if isinstance(submodule, QuantModule) and not submodule.disable_act_quant:
            return True
        if isinstance(submodule, BaseQuantBlock) and hasattr(submodule, "act_quantizer"):
            return True
    return False


def mark_module_trained(module: nn.Module):
    for submodule in module.modules():
        if isinstance(submodule, (QuantModule, BaseQuantBlock)):
            submodule.trained = True


def is_regnetxms_arch(arch: str) -> bool:
    return arch in hubconf.REGNETXMS_ARCHES


def collect_effective_act_quantizer_names(model: nn.Module):
    names = []
    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            if module.disable_act_quant:
                continue
            names.append(name)
        elif isinstance(module, BaseQuantBlock) and hasattr(module, "act_quantizer"):
            names.append(name)
    return names


def expected_regnetxms_act_quantizer_names(model: nn.Module):
    expected = []
    for stage_name in ("s1", "s2", "s3", "s4"):
        stage = getattr(model, stage_name)
        for block_name, _ in stage.named_children():
            prefix = "{}.{}".format(stage_name, block_name)
            expected.extend(
                [
                    prefix + ".pre_activation1",
                    prefix + ".conv1",
                    prefix + ".conv2",
                ]
            )
    expected.append("final_conv")
    return expected


def check_regnetxms_act_quant_points(model: QuantModel, arch: str):
    if not is_regnetxms_arch(arch):
        return
    base_model = model.model
    actual = collect_effective_act_quantizer_names(base_model)
    expected = expected_regnetxms_act_quantizer_names(base_model)
    actual_set = set(actual)
    expected_set = set(expected)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    print(
        "RegNetX-MS activation quantizer points: actual={} expected={}".format(
            len(actual),
            len(expected),
        )
    )
    if missing or extra:
        raise ValueError(
            "RegNetX-MS activation quantizer point mismatch; missing={}, extra={}".format(
                missing,
                extra,
            )
        )


def check_regnetxms_group_act_scale(model: QuantModel, arch: str, enabled: bool):
    if not is_regnetxms_arch(arch):
        if enabled:
            raise ValueError("--regnetxms_group_act_scale is only supported for regnetxms_* architectures")
        return
    configured = []
    expected = []
    for stage_name in ("s1", "s2", "s3", "s4"):
        stage = getattr(model.model, stage_name)
        for block_name, block in stage.named_children():
            conv1 = getattr(block, "conv1", None)
            conv2 = getattr(block, "conv2", None)
            if not isinstance(conv1, QuantModule) or not isinstance(conv2, QuantModule):
                continue
            groups = int(conv2.fwd_kwargs.get("groups", 1))
            for conv_name, conv in (("conv1", conv1), ("conv2", conv2)):
                group_count = getattr(conv.act_quantizer, "group_count", None)
                name = "{}.{}.{}".format(stage_name, block_name, conv_name)
                if groups > 1:
                    expected.append((name, groups))
                if group_count is not None:
                    configured.append((name, int(group_count)))
    if enabled:
        if configured != expected:
            raise ValueError(
                "RegNetX-MS group activation scale mismatch; configured={}, expected={}".format(
                    configured,
                    expected,
                )
            )
        print("RegNetX-MS group activation scale enabled for {} grouped-conv adjacent point(s)".format(len(configured)))
    elif configured:
        raise ValueError("RegNetX-MS group activation scale is disabled but found configured={}".format(configured))


def check_mobilenetv2_dw_act_per_channel(model: QuantModel, arch: str, enabled: bool):
    if arch != "mobilenetv2":
        if enabled:
            raise ValueError("--mobilenetv2_dw_act_per_channel is only supported for mobilenetv2")
        return

    expected = model._mobilenetv2_dw_adjacent_act_points()
    expected = [(name, int(group_count)) for name, _, group_count in expected]
    configured = []
    for name, module, _ in model._mobilenetv2_dw_adjacent_act_points():
        group_count = getattr(module.act_quantizer, "group_count", None)
        if group_count is not None:
            configured.append((name, int(group_count)))

    if enabled:
        if configured != expected:
            raise ValueError(
                "MobileNetV2 DW activation per-channel scale mismatch; configured={}, expected={}".format(
                    configured,
                    expected,
                )
            )
        print("MobileNetV2 DW-adjacent activation per-channel scale enabled for {} points".format(len(configured)))
    elif configured:
        raise ValueError(
            "MobileNetV2 DW activation per-channel scale is disabled but found configured={}".format(configured)
        )


def load_source_model(arch: str, checkpoint_path: str = ""):
    if is_regnetxms_arch(arch) and not checkpoint_path:
        raise ValueError("RegNetX-MS requires --checkpoint_path because PD-Quant has no built-in FP weights")
    model = getattr(hubconf, arch)(pretrained=not checkpoint_path)
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
        model.load_state_dict(state_dict)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ImageNet ANN/QANN entrypoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", default=1005, type=int, help="random seed for results reproduction")
    parser.add_argument(
        "--arch",
        default="resnet18ms_maxpool",
        type=str,
        help="model name",
        choices=[
            "resnet18",
            "resnet34",
            "resnet50",
            "mobilenetv2",
            "regnetx_600m",
            "regnetx_3200m",
            "mnasnet",
            "resnet18ms",
            "resnet18ms_maxpool",
            "resnet34ms",
            "resnet34ms_maxpool",
            "resnet50ms",
            "resnet50ms_maxpool",
            *hubconf.REGNETXMS_ARCHES,
        ],
    )
    parser.add_argument("--batch_size", default=128, type=int, help="mini-batch size for data loader")
    parser.add_argument("--workers", default=8, type=int, help="number of workers for data loader")
    parser.add_argument("--data_path", default="/home1/datasets/Imagenet", type=str, help="path to ImageNet data")
    parser.add_argument(
        "--cali_split",
        default="auto",
        type=str,
        choices=["auto", "train", "val"],
        help="split used to draw calibration samples; auto falls back to val when train is unavailable",
    )
    parser.add_argument("--checkpoint_path", default="", type=str, help="optional source ANN checkpoint path")
    parser.add_argument("--eval_ann_only", action="store_true", help="only run the ANN baseline and exit")
    parser.add_argument(
        "--eval_ann_baseline",
        action="store_true",
        help="run the ANN baseline before quantization",
    )

    parser.add_argument("--n_bits_w", default=4, type=int, help="bitwidth for weight quantization")
    parser.add_argument("--channel_wise", default=True, help="apply channel_wise quantization for weights")
    parser.add_argument("--n_bits_a", default=4, type=int, help="bitwidth for activation quantization")
    parser.add_argument(
        "--n_levels_a",
        default=None,
        type=int,
        help="number of activation quantization levels; overrides n_bits_a when provided",
    )
    parser.add_argument("--disable_8bit_head_stem", action="store_true")
    parser.add_argument(
        "--classifier_input_8bit",
        action="store_true",
        help="keep the classifier input activation at 8-bit instead of restoring it to the global activation level",
    )
    parser.add_argument("--disable_weight_quant", action="store_true", help="keep weights in full precision")
    parser.add_argument(
        "--act_only_reconstruction",
        action="store_true",
        help="run layer/block reconstruction with activation quantization only",
    )
    parser.add_argument(
        "--regnetxms_group_act_scale",
        action="store_true",
        help="use group-wise activation scales at RegNetX-MS grouped-conv input and output points",
    )
    parser.add_argument(
        "--mobilenetv2_dw_act_per_channel",
        action="store_true",
        help="use per-channel activation scales only at MobileNetV2 quantization points adjacent to depthwise conv",
    )

    parser.add_argument("--num_samples", default=1024, type=int, help="size of the calibration dataset")
    parser.add_argument("--iters_w", default=20000, type=int, help="number of iteration for adaround")
    parser.add_argument("--recon_batch_size", default=32, type=int, help="mini-batch size for reconstruction")
    parser.add_argument("--dc_iters", default=500, type=int, help="number of optimization steps for DC input correction")
    parser.add_argument("--weight", default=0.01, type=float, help="rounding cost weight")
    parser.add_argument("--keep_cpu", action="store_true", help="keep the calibration data on cpu")
    parser.add_argument("--b_start", default=20, type=int, help="temperature at the beginning of calibration")
    parser.add_argument("--b_end", default=2, type=int, help="temperature at the end of calibration")
    parser.add_argument("--warmup", default=0.2, type=float, help="warmup ratio")
    parser.add_argument("--lr", default=4e-5, type=float, help="learning rate for LSQ")
    parser.add_argument(
        "--init_wmode", default="mse", type=str, choices=["minmax", "mse", "minmax_scale"], help="weight init mode"
    )
    parser.add_argument(
        "--init_amode", default="mse", type=str, choices=["minmax", "mse", "minmax_scale"], help="act init mode"
    )
    parser.add_argument("--prob", default=0.5, type=float)
    parser.add_argument("--input_prob", default=0.5, type=float)
    parser.add_argument("--lamb_r", default=0.1, type=float, help="rounding regularization weight")
    parser.add_argument("--T", default=4.0, type=float, help="temperature coefficient for KL divergence")
    parser.add_argument("--bn_lr", default=1e-3, type=float, help="learning rate for DC")
    parser.add_argument("--lamb_c", default=0.02, type=float, help="hyper-parameter for DC")
    parser.add_argument(
        "--save_recon_checkpoint",
        default="",
        type=str,
        help="path or directory to save the post-reconstruction QuantModel checkpoint",
    )
    args = parser.parse_args()

    seed_all(args.seed)
    cali_loader, test_loader, cali_split_used = build_imagenet_data(
        batch_size=args.batch_size,
        workers=args.workers,
        data_path=args.data_path,
        cali_split=args.cali_split,
    )
    if cali_split_used != "train":
        print(
            "Calibration loader is using '{}' because no local train split is available. "
            "This is suitable for bring-up, not a formal quantization baseline.".format(cali_split_used)
        )

    cnn = load_source_model(args.arch, checkpoint_path=args.checkpoint_path)
    cnn.cuda()
    cnn.eval()

    ann_source_ref = args.checkpoint_path or "hubconf.{}(pretrained=True)".format(args.arch)
    if args.eval_ann_baseline or args.eval_ann_only:
        print("Evaluating ANN baseline for arch={} from {}".format(args.arch, ann_source_ref))
        validate_model(test_loader, cnn, label="ANN")
    else:
        print("Skipping ANN baseline evaluation; pass --eval_ann_baseline to enable it.")

    if args.eval_ann_only:
        raise SystemExit(0)

    fp_model = copy.deepcopy(cnn)
    fp_model.cuda()
    fp_model.eval()

    act_levels = get_effective_activation_levels(args)

    wq_params = {"n_bits": args.n_bits_w, "channel_wise": args.channel_wise, "scale_method": args.init_wmode}
    aq_params = {
        "n_levels": act_levels,
        "channel_wise": False,
        "scale_method": args.init_amode,
        "leaf_param": True,
        "prob": args.prob,
    }

    fp_model = QuantModel(model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, is_fusing=False)
    if args.mobilenetv2_dw_act_per_channel:
        if args.arch != "mobilenetv2":
            raise ValueError("--mobilenetv2_dw_act_per_channel is only supported for mobilenetv2")
        configured_mobilenet_points = fp_model.set_mobilenetv2_dw_act_per_channel(True)
        if len(configured_mobilenet_points) == 0:
            raise ValueError("--mobilenetv2_dw_act_per_channel did not find any DW-adjacent activation points")
    if args.regnetxms_group_act_scale:
        fp_model.set_regnetxms_group_act_scale(True)
    fp_model.cuda()
    fp_model.eval()
    fp_model.set_quant_state(False, False)

    qnn = QuantModel(model=cnn, weight_quant_params=wq_params, act_quant_params=aq_params)
    if args.mobilenetv2_dw_act_per_channel:
        if args.arch != "mobilenetv2":
            raise ValueError("--mobilenetv2_dw_act_per_channel is only supported for mobilenetv2")
        configured_mobilenet_points = qnn.set_mobilenetv2_dw_act_per_channel(True)
        if len(configured_mobilenet_points) == 0:
            raise ValueError("--mobilenetv2_dw_act_per_channel did not find any DW-adjacent activation points")
    if args.regnetxms_group_act_scale:
        configured_group_points = qnn.set_regnetxms_group_act_scale(True)
        if configured_group_points == 0:
            raise ValueError("--regnetxms_group_act_scale did not find any grouped RegNetX-MS activation points")
    qnn.cuda()
    qnn.eval()
    if not args.disable_8bit_head_stem:
        print("Setting the first and the last layer to 8-bit")
        qnn.set_first_last_layer_to_8bit()
        if not args.classifier_input_8bit:
            restore_classifier_input_activation_levels(qnn, act_levels)

    qnn.disable_network_output_quantization()
    check_regnetxms_act_quant_points(qnn, args.arch)
    check_regnetxms_group_act_scale(qnn, args.arch, args.regnetxms_group_act_scale)
    check_mobilenetv2_dw_act_per_channel(qnn, args.arch, args.mobilenetv2_dw_act_per_channel)
    print("the quantized model is below!")
    print(qnn)
    cali_data, cali_target = get_train_samples(cali_loader, num_samples=args.num_samples)

    kwargs = dict(
        cali_data=cali_data,
        batch_size=args.recon_batch_size,
        iters=args.iters_w,
        dc_iters=args.dc_iters,
        weight=args.weight,
        b_range=(args.b_start, args.b_end),
        warmup=args.warmup,
        opt_mode="mse",
        lr=args.lr,
        input_prob=args.input_prob,
        keep_gpu=not args.keep_cpu,
        lamb_r=args.lamb_r,
        T=args.T,
        bn_lr=args.bn_lr,
        lamb_c=args.lamb_c,
    )

    def reconstruct_model(weight_quant: bool, optimize_weight: bool = None,
                          use_round_loss: bool = True, bake_weight: bool = False):
        def set_reconstruction_target(module, fp_module):
            recon_kwargs = dict(kwargs)
            recon_kwargs["weight_quant"] = weight_quant
            recon_kwargs["optimize_weight"] = optimize_weight
            recon_kwargs["use_round_loss"] = use_round_loss
            recon_kwargs["bake_weight"] = bake_weight
            if isinstance(module, QuantModule):
                layer_reconstruction(qnn, fp_model, module, fp_module, **recon_kwargs)
            elif isinstance(module, BaseQuantBlock):
                block_reconstruction(qnn, fp_model, module, fp_module, **recon_kwargs)
            else:
                raise NotImplementedError

        def recon_model(model: nn.Module, fp_model: nn.Module):
            for (name, module), (_, fp_module) in zip(model.named_children(), fp_model.named_children()):
                if not weight_quant and not has_effective_act_quant(module):
                    mark_module_trained(module)
                    continue
                if isinstance(module, QuantModule):
                    print("Reconstruction for layer {}".format(name))
                    set_reconstruction_target(module, fp_module)
                elif isinstance(module, BaseQuantBlock):
                    print("Reconstruction for block {}".format(name))
                    set_reconstruction_target(module, fp_module)
                else:
                    recon_model(module, fp_module)

        recon_model(qnn, fp_model)

    if args.disable_weight_quant:
        if args.act_only_reconstruction:
            print("Weight quantization disabled, running activation-only reconstruction")
            reconstruct_model(weight_quant=False, optimize_weight=False, use_round_loss=False)
        else:
            print(
                "Weight quantization disabled, running FP-soft AdaRound reconstruction with W{} grid".format(
                    args.n_bits_w
                )
            )
            set_weight_quantize_params(qnn)
            reconstruct_model(weight_quant=False, optimize_weight=True, use_round_loss=False, bake_weight=True)
        qnn.set_quant_state(weight_quant=False, act_quant=True)
    else:
        set_weight_quantize_params(qnn)
        reconstruct_model(weight_quant=True)
        qnn.set_quant_state(weight_quant=True, act_quant=True)

    if args.save_recon_checkpoint:
        checkpoint_path = resolve_recon_checkpoint_path(args)
        checkpoint = save_reconstruction_checkpoint(
            model=qnn,
            path=checkpoint_path,
            args=args,
            source_model_ref=ann_source_ref,
        )
        print(
            "Saved reconstruction checkpoint ({}) to {}".format(
                "fp-soft-adaround" if checkpoint["fp_soft_adaround"] else "standard",
                os.path.abspath(checkpoint_path),
            )
        )

    calibration_print_freq = max(1, (cali_data.size(0) + args.batch_size - 1) // args.batch_size)
    calibration_acc = validate_tensor_data(
        cali_data,
        cali_target,
        qnn,
        batch_size=args.batch_size,
        label="Calibration",
        print_freq=calibration_print_freq,
    )
    activation_precision = format_activation_precision(args)
    if use_fp_soft_adaround(args):
        validation_acc = validate_model(test_loader, qnn, label="QANN")
        print(
            "FP-soft AdaRound (W{} grid, {}) accuracy: {}".format(
                args.n_bits_w, activation_precision, validation_acc[0]
            )
        )
    else:
        effective_w_bits = 32 if args.disable_weight_quant else args.n_bits_w
        validation_acc = validate_model(test_loader, qnn, label="QANN")
        print(
            "Full quantization (W{} {}) accuracy: {}".format(
                effective_w_bits, activation_precision, validation_acc[0]
            )
        )
    print(
        "Calibration subset vs validation Acc@1: {:.3f} vs {:.3f} (gap {:.3f})".format(
            calibration_acc[0], validation_acc[0], calibration_acc[0] - validation_acc[0]
        )
    )
