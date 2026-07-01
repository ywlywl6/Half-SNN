import logging

from .resnet import *
from .resnet_cifar import *
from .resnet_ms import *
from .regnet import *
from .regnet_ms import *


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def create_model(args):
    logger = logging.getLogger()
    pretrained_path = _cfg_get(args, 'pre_trained_path', None)
    use_pretrained = bool(_cfg_get(args, 'pre_trained', False))

    model = None
    if args.dataloader.dataset == 'imagenet':
        if args.arch == 'resnet18':
            model = resnet18(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet34':
            model = resnet34(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet50':
            model = resnet50(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet101':
            model = resnet101(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet152':
            model = resnet152(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet18ms':
            model = resnet18ms(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet34ms':
            model = resnet34ms(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet50ms':
            model = resnet50ms(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch in REGNET_MODEL_NAMES:
            model = create_regnet_model(args.arch, pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch in REGNETMS_MODEL_NAMES:
            model = create_regnet_ms_model(args.arch, pretrained=use_pretrained, pretrained_path=pretrained_path)
    elif args.dataloader.dataset == 'cifar10':
        if args.arch == 'resnet20':
            model = resnet20(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet32':
            model = resnet32(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet44':
            model = resnet44(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet56':
            model = resnet56(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet110':
            model = resnet152(pretrained=use_pretrained, pretrained_path=pretrained_path)
        elif args.arch == 'resnet1202':
            model = resnet1202(pretrained=use_pretrained, pretrained_path=pretrained_path)

    if model is None:
        logger.error('Model architecture `%s` for `%s` dataset is not supported' % (args.arch, args.dataloader.dataset))
        exit(-1)

    msg = 'Created `%s` model for `%s` dataset' % (args.arch, args.dataloader.dataset)
    msg += '\n          Use pre-trained model = %s' % use_pretrained
    msg += '\n          Pre-trained path = %s' % (pretrained_path if pretrained_path else '<none>')
    logger.info(msg)

    return model
