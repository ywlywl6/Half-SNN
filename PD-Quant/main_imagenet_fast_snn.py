import argparse
import os

import torch

from data.imagenet import build_imagenet_data
from main_imagenet import validate_model
from snn import build_imagenet_resnet_fast_snn, build_qann_from_reconstruction_checkpoint


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate ImageNet temporal SNN for ResNetMS/RegNetX-MS from reconstruction checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--recon_checkpoint_path",
        type=str,
        required=True,
        help="path to a saved QuantModel reconstruction checkpoint",
    )
    parser.add_argument("--data_path", type=str, default="/home1/datasets/Imagenet", help="path to ImageNet data")
    parser.add_argument("--batch_size", type=int, default=128, help="mini-batch size for evaluation")
    parser.add_argument("--workers", type=int, default=8, help="number of workers for data loader")
    parser.add_argument("--device", type=str, default="cuda", help="device for evaluation")
    parser.add_argument("--print_freq", type=int, default=100, help="validation log frequency")
    parser.add_argument("--num_batches", type=int, default=0, help="limit validation batches; <=0 runs the full val set")
    parser.add_argument(
        "--stem_mode",
        type=str,
        default="post_pool_encode",
        choices=["post_pool_encode", "input_repeat"],
        help="stem/input encoding; temporal mode computes the static stem once and repeats its per-step contribution",
    )
    parser.add_argument(
        "--maxpool_mode",
        type=str,
        default="sum_pool_reencode",
        choices=["sum_pool_reencode", "temporal_pool"],
        help="maxpool handling for scaled mode with stem_mode=input_repeat; unused in temporal mode",
    )
    parser.add_argument("--disable_8bit_head_stem", action="store_true", help="override checkpoint head/stem 8-bit")
    parser.add_argument(
        "--classifier_input_8bit",
        action="store_true",
        help="override checkpoint and keep classifier input activation at 8-bit",
    )
    parser.add_argument(
        "--unsigned",
        action="store_true",
        help="disable Fast-SNN signed inhibitory spikes and use unsigned IF spikes",
    )
    parser.add_argument(
        "--conversion_mode",
        type=str,
        default="temporal",
        choices=["temporal", "threshold", "scaled"],
        help="temporal preserves time across MS residual blocks; scaled and threshold select the earlier conversion implementations",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _, test_loader, _ = build_imagenet_data(
        batch_size=args.batch_size,
        workers=args.workers,
        data_path=args.data_path,
        cali_split="val",
    )

    qann_model, meta, checkpoint = build_qann_from_reconstruction_checkpoint(
        checkpoint_path=args.recon_checkpoint_path,
        device=device,
        disable_8bit_head_stem=args.disable_8bit_head_stem if args.disable_8bit_head_stem else None,
        classifier_input_8bit=args.classifier_input_8bit if args.classifier_input_8bit else None,
    )
    arch = checkpoint["arch"]
    signed = not args.unsigned
    snn_model = build_imagenet_resnet_fast_snn(
        qann_model,
        meta,
        default_n_levels=checkpoint["n_levels_a"],
        stem_mode=args.stem_mode,
        maxpool_mode=args.maxpool_mode,
        signed=signed,
        conversion_mode=args.conversion_mode,
    )
    print(
        "Loaded reconstruction checkpoint {} for arch={} with T={} using Fast-SNN {} {} spikes "
        "(head/stem 8-bit={}, classifier_input_8bit={})".format(
            os.path.abspath(args.recon_checkpoint_path),
            arch,
            int(checkpoint["n_levels_a"]) - 1,
            args.conversion_mode,
            "signed" if signed else "unsigned",
            not bool(meta.get("disable_8bit_head_stem", False)),
            bool(meta.get("classifier_input_8bit", False)),
        )
    )

    snn_model.to(device)
    snn_model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        print(
            "CUDA memory after model load: allocated={:.1f} MiB reserved={:.1f} MiB".format(
                torch.cuda.memory_allocated(device) / 1024 / 1024,
                torch.cuda.memory_reserved(device) / 1024 / 1024,
            )
        )
    validate_model(
        test_loader,
        snn_model,
        device=device,
        print_freq=args.print_freq,
        label="Fast-SNN",
        max_batches=args.num_batches,
    )
    if device.type == "cuda":
        print(
            "CUDA memory after validation: allocated={:.1f} MiB reserved={:.1f} MiB peak_allocated={:.1f} MiB".format(
                torch.cuda.memory_allocated(device) / 1024 / 1024,
                torch.cuda.memory_reserved(device) / 1024 / 1024,
                torch.cuda.max_memory_allocated(device) / 1024 / 1024,
            )
        )
