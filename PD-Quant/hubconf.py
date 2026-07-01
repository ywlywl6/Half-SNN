import importlib.util
import importlib
from pathlib import Path
import sys
from models.resnet import resnet18 as _resnet18
from models.resnet import resnet34 as _resnet34
from models.resnet import resnet50 as _resnet50
from models.mobilenetv2 import mobilenetv2 as _mobilenetv2
from models.mnasnet import mnasnet as _mnasnet
from models.regnet import regnetx_600m as _regnetx_600m
from models.regnet import regnetx_3200m as _regnetx_3200m
import torch
dependencies = ['torch']
_repo_root = Path(__file__).resolve().parent.parent
REGNETXMS_ARCHES = (
    'regnetxms_002',
    'regnetxms_004',
    'regnetxms_004_tv',
    'regnetxms_006',
    'regnetxms_008',
    'regnetxms_016',
    'regnetxms_032',
    'regnetxms_040',
    'regnetxms_064',
    'regnetxms_080',
    'regnetxms_120',
    'regnetxms_160',
    'regnetxms_320',
)
model_path = {
    'resnet18': str(_repo_root / 'pretrained_weights' / 'BRECQ' / 'resnet18_imagenet.pth.tar'),
    'resnet34': str(_repo_root / 'pytorch-image-models' / 'pretrained_weights' / 'resnet34_tv_v1.pth'),
    'resnet50': str(_repo_root / 'pretrained_weights' / 'BRECQ' / 'resnet50_imagenet.pth.tar'),
    'mbv2': str(_repo_root / 'pretrained_weights' / 'mobilenetv2.pth.tar'),
    'reg600m': str(_repo_root / 'pretrained_weights' / 'regnet_600m.pth.tar'),
    'reg3200m': str(_repo_root / 'pretrained_weights' / 'regnet_3200m.pth.tar'),
    'mnasnet': str(_repo_root / 'pretrained_weights' / 'mnasnet.pth.tar'),
    'resnet18ms': str(_repo_root / 'pretrained_weights' / 'resnet18ms.pth.tar'),
    'resnet34ms': str(_repo_root / 'pretrained_weights' / 'resnet34ms.pth.tar'),
    'resnet18ms_maxpool': str(_repo_root / 'pretrained_weights' / 'resnet18ms_maxpool.pth.tar'),
    'resnet34ms_maxpool': str(_repo_root / 'pretrained_weights' / 'resnet34ms_maxpool.pth.tar'),
    'resnet50ms': str(_repo_root / 'pretrained_weights' / 'resnet50ms.pth.tar'),
    'resnet50ms_maxpool': str(_repo_root / 'pretrained_weights' / 'resnet50ms_maxpool.pth.tar'),
}

_cifar_hubconf = None
_custom_resnet = None


def _load_cifar_hubconf():
    global _cifar_hubconf
    if _cifar_hubconf is None:
        hubconf_path = Path(__file__).resolve().parent.parent / 'pytorch_resnet_cifar10' / 'hubconf.py'
        spec = importlib.util.spec_from_file_location('pytorch_resnet_cifar10_hubconf', hubconf_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        _cifar_hubconf = module
    return _cifar_hubconf


def _load_custom_resnet():
    global _custom_resnet
    if _custom_resnet is None:
        timm_root = Path(__file__).resolve().parent.parent / 'pytorch-image-models'
        timm_root_str = str(timm_root)
        if timm_root_str not in sys.path:
            sys.path.insert(0, timm_root_str)
        _custom_resnet = importlib.import_module('custom_resnet')
    return _custom_resnet


def _load_checkpoint_state_dict(path: str):
    checkpoint = torch.load(path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    if any(key.startswith('module.') for key in state_dict):
        state_dict = {key.removeprefix('module.'): value for key, value in state_dict.items()}
    return state_dict


def resnet18(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _resnet18(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet18']))
    return model


def resnet34(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _resnet34(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet34']))
    return model


def resnet50(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _resnet50(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet50']))
    return model


def mobilenetv2(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _mobilenetv2(**kwargs)
    if pretrained:
        checkpoint = torch.load(model_path['mbv2'], map_location='cpu')
        model.load_state_dict(checkpoint['model'])
    return model


def regnetx_600m(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _regnetx_600m(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['reg600m']))
    return model


def regnetx_3200m(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _regnetx_3200m(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['reg3200m']))
    return model


def mnasnet(pretrained=False, **kwargs):
    # Call the model, load pretrained weights
    model = _mnasnet(**kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['mnasnet']))
    return model


def _regnetxms(variant: str, pretrained=False, **kwargs):
    if pretrained:
        raise ValueError(
            '{} does not have a built-in pretrained path in PD-Quant; pass --checkpoint_path for FP weights'.format(
                variant
            )
        )
    return getattr(_load_custom_resnet(), variant)(pretrained=False, **kwargs)


def regnetxms_002(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_002', pretrained=pretrained, **kwargs)


def regnetxms_004(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_004', pretrained=pretrained, **kwargs)


def regnetxms_004_tv(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_004_tv', pretrained=pretrained, **kwargs)


def regnetxms_006(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_006', pretrained=pretrained, **kwargs)


def regnetxms_008(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_008', pretrained=pretrained, **kwargs)


def regnetxms_016(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_016', pretrained=pretrained, **kwargs)


def regnetxms_032(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_032', pretrained=pretrained, **kwargs)


def regnetxms_040(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_040', pretrained=pretrained, **kwargs)


def regnetxms_064(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_064', pretrained=pretrained, **kwargs)


def regnetxms_080(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_080', pretrained=pretrained, **kwargs)


def regnetxms_120(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_120', pretrained=pretrained, **kwargs)


def regnetxms_160(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_160', pretrained=pretrained, **kwargs)


def regnetxms_320(pretrained=False, **kwargs):
    return _regnetxms('regnetxms_320', pretrained=pretrained, **kwargs)


def resnet18ms_maxpool(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet18ms_maxpool(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet18ms_maxpool']))
    return model


def resnet18ms(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet18ms(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet18ms']))
    return model


def resnet34ms(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet34ms(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet34ms']))
    return model


def resnet34ms_maxpool(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet34ms_maxpool(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet34ms_maxpool']))
    return model


def resnet50ms(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet50ms(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet50ms']))
    return model


def resnet50ms_maxpool(pretrained=False, **kwargs):
    model = _load_custom_resnet().resnet50ms_maxpool(pretrained=False, **kwargs)
    if pretrained:
        model.load_state_dict(_load_checkpoint_state_dict(model_path['resnet50ms_maxpool']))
    return model


def resnet20(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet20(pretrained=pretrained, **kwargs)


def resnet20ms(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet20ms(pretrained=pretrained, **kwargs)


def resnet32(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet32(pretrained=pretrained, **kwargs)


def resnet44(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet44(pretrained=pretrained, **kwargs)


def resnet56(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet56(pretrained=pretrained, **kwargs)


def resnet110(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet110(pretrained=pretrained, **kwargs)


def resnet1202(pretrained=False, **kwargs):
    return _load_cifar_hubconf().resnet1202(pretrained=pretrained, **kwargs)
