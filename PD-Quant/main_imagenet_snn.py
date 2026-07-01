import argparse
import os

import torch

from data.imagenet import build_imagenet_data
from main_imagenet import load_source_model, validate_model
from snn import build_imagenet_resnet_snn, build_qann_from_reconstruction_checkpoint, load_act_meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate ImageNet SNN converted from act_meta or reconstruction checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--act_meta_path", type=str, default="", help="path to exported activation metadata")
    parser.add_argument(
        "--recon_checkpoint_path",
        type=str,
        default="",
        help="path to a saved QuantModel reconstruction checkpoint; when provided, act_meta and QANN are rebuilt from it",
    )
    parser.add_argument("--arch", type=str, default="", help="override architecture stored in act_meta")
    parser.add_argument("--checkpoint_path", type=str, default="", help="optional source ANN checkpoint path")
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
        help="stem/input encoding conversion mode",
    )
    parser.add_argument(
        "--maxpool_mode",
        type=str,
        default="sum_pool_reencode",
        choices=["sum_pool_reencode", "temporal_pool"],
        help="maxpool handling for stem_mode=input_repeat",
    )
    parser.add_argument("--disable_8bit_head_stem", action="store_true", help="override checkpoint head/stem 8-bit")
    parser.add_argument(
        "--classifier_input_8bit",
        action="store_true",
        help="override checkpoint and keep classifier input activation at 8-bit",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if not args.act_meta_path and not args.recon_checkpoint_path:
        raise ValueError("Please provide --act_meta_path or --recon_checkpoint_path")

    _, test_loader, _ = build_imagenet_data(
        batch_size=args.batch_size,
        workers=args.workers,
        data_path=args.data_path,
        cali_split="val",
    )

    if args.recon_checkpoint_path:
        qann_model, meta, checkpoint = build_qann_from_reconstruction_checkpoint(
            checkpoint_path=args.recon_checkpoint_path,
            device=device,
            disable_8bit_head_stem=args.disable_8bit_head_stem if args.disable_8bit_head_stem else None,
            classifier_input_8bit=args.classifier_input_8bit if args.classifier_input_8bit else None,
        )
        arch = checkpoint["arch"]
        snn_model = build_imagenet_resnet_snn(
            qann_model,
            meta,
            default_n_levels=checkpoint["n_levels_a"],
            stem_mode=args.stem_mode,
            maxpool_mode=args.maxpool_mode,
        )
        print(
            "Loaded reconstruction checkpoint {} for arch={} with T={} (head/stem 8-bit={}, classifier_input_8bit={})".format(
                os.path.abspath(args.recon_checkpoint_path),
                arch,
                int(checkpoint["n_levels_a"]) - 1,
                not bool(meta.get("disable_8bit_head_stem", False)),
                bool(meta.get("classifier_input_8bit", False)),
            )
        )
    else:
        meta = load_act_meta(args.act_meta_path)
        arch = args.arch or meta["arch"]
        ann_model = load_source_model(arch=arch, checkpoint_path=args.checkpoint_path)
        ann_model.eval()
        snn_model = build_imagenet_resnet_snn(
            ann_model,
            meta,
            stem_mode=args.stem_mode,
            maxpool_mode=args.maxpool_mode,
        )
        global_levels = meta.get("global_n_levels")
        print(
            "Loaded act_meta from {} for arch={} with T={} using fused conv-bn + IFNode".format(
                os.path.abspath(args.act_meta_path),
                arch,
                "unknown" if global_levels is None else global_levels - 1,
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
        label="SNN",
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
