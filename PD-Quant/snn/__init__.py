from .act_meta import apply_act_meta, collect_act_meta, export_act_meta, load_act_meta
from .recon_checkpoint import (
    build_qann_from_reconstruction_checkpoint,
    infer_default_activation_levels,
    load_reconstruction_checkpoint,
    try_load_source_ann_from_reconstruction_checkpoint,
)
from .shortcut_meta import (
    ROUTE_NAME_IDENTITY1,
    ROUTE_NAME_SDRN,
    collect_resnet20_sdrn_shortcut_meta,
    export_resnet20_sdrn_shortcut_meta,
    list_identity_shortcut_block_names,
    load_shortcut_meta,
    summarize_shortcut_meta,
)


def build_cifar_resnet_snn(*args, **kwargs):
    from .cifar_resnet_snn import build_cifar_resnet_snn as _build_cifar_resnet_snn

    return _build_cifar_resnet_snn(*args, **kwargs)


def build_cifar_resnet_snn_signed(*args, **kwargs):
    from .cifar_resnet_snn_signed import build_cifar_resnet_snn as _build_cifar_resnet_snn_signed

    return _build_cifar_resnet_snn_signed(*args, **kwargs)


def build_imagenet_resnet_snn(*args, **kwargs):
    from .imagenet_resnet_snn import build_imagenet_resnet_snn as _build_imagenet_resnet_snn

    return _build_imagenet_resnet_snn(*args, **kwargs)


def build_imagenet_resnet_fast_snn(*args, **kwargs):
    from .imagenet_resnet_fast_snn import build_imagenet_resnet_fast_snn as _build_imagenet_resnet_fast_snn

    return _build_imagenet_resnet_fast_snn(*args, **kwargs)
