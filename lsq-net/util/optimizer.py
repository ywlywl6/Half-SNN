import logging
import math

import torch as t

from quan.func import QuanConv2d, QuanLinear, has_trs_quantizer
from quan.quantizer.quantizer import Quantizer

from .trs_optimizer import TRSAdam, TRSSGD


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def _collect_direct_quantizer_params(quantizer, scale_params, seen):
    for param in quantizer.parameters(recurse=False):
        if param.requires_grad and id(param) not in seen:
            scale_params.append(param)
            seen.add(id(param))


def _collect_param_groups(model, trs_enabled):
    quantized_weights = []
    scale_params = []
    other_params = []
    seen = set()

    for module in model.modules():
        if isinstance(module, (QuanConv2d, QuanLinear)):
            if module.weight.requires_grad and id(module.weight) not in seen:
                if trs_enabled and module.weight_quantized:
                    quantized_weights.append(module.weight)
                else:
                    other_params.append(module.weight)
                seen.add(id(module.weight))

            if module.bias is not None and module.bias.requires_grad and id(module.bias) not in seen:
                other_params.append(module.bias)
                seen.add(id(module.bias))

            for quantizer in (module.quan_w_fn, module.quan_a_fn):
                _collect_direct_quantizer_params(quantizer, scale_params, seen)

    for module in model.modules():
        if isinstance(module, Quantizer):
            _collect_direct_quantizer_params(module, scale_params, seen)

    for param in model.parameters():
        if param.requires_grad and id(param) not in seen:
            other_params.append(param)
            seen.add(id(param))

    return quantized_weights, scale_params, other_params


def create_optimizer(args, model):
    logger = logging.getLogger()

    opt_name = str(_cfg_get(args.optimizer, 'name', 'SGD')).upper()
    base_lr = float(args.optimizer.learning_rate)
    momentum = float(_cfg_get(args.optimizer, 'momentum', 0.0))
    weight_decay = float(_cfg_get(args.optimizer, 'weight_decay', 0.0))
    scale_lr_factor = float(_cfg_get(args.optimizer, 'scale_lr_factor', 0.1))
    trs_momentum = float(_cfg_get(args.optimizer, 'trs_momentum', 0.99))
    trs_lambda = _cfg_get(args.optimizer, 'trs_lambda', None)

    using_trs_optimizer = opt_name in {'SGDT', 'ADAMT'}
    using_trs_quantizer = has_trs_quantizer(model)

    quantized_weights, scale_params, other_params = _collect_param_groups(
        model, trs_enabled=using_trs_optimizer
    )

    if using_trs_optimizer:
        if trs_lambda is None:
            raise ValueError(f'optimizer.trs_lambda is required when optimizer.name={opt_name}.')
        if args.quan.weight.bit is None:
            raise ValueError('TRS optimizer requires quantized weights.')

        initial_target_tr = float(trs_lambda) * math.sqrt(float(args.quan.weight.bit))
        param_groups = []
        if quantized_weights:
            param_groups.append({
                'params': quantized_weights,
                'lr': initial_target_tr,
                'momentum_tr': trs_momentum,
                'alpha': base_lr,
            })
        if other_params:
            param_groups.append({'params': other_params})
        if scale_params:
            param_groups.append({
                'params': scale_params,
                'lr': base_lr * scale_lr_factor,
                'weight_decay': 0.0,
                'momentum': 0.0,
            })

        if opt_name == 'SGDT':
            optimizer = TRSSGD(
                param_groups,
                lr=base_lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        else:
            optimizer = TRSAdam(
                param_groups,
                lr=base_lr,
                weight_decay=weight_decay,
            )

        logger.info(
            'Created %s optimizer: quantized_weights=%d, scale_params=%d, other_params=%d, '
            'base_lr=%.3e, initial_target_tr=%.3e, trs_momentum=%.2f',
            opt_name,
            sum(p.numel() for p in quantized_weights),
            sum(p.numel() for p in scale_params),
            sum(p.numel() for p in other_params),
            base_lr,
            initial_target_tr,
            trs_momentum,
        )
        return optimizer

    if scale_params:
        main_params = quantized_weights + other_params
        param_groups = []
        if main_params:
            param_groups.append({'params': main_params})
        if scale_params:
            param_groups.append({
                'params': scale_params,
                'lr': base_lr * scale_lr_factor,
                'weight_decay': 0.0,
            })

        if opt_name == 'ADAM':
            optimizer = t.optim.Adam(param_groups, lr=base_lr, weight_decay=weight_decay)
        elif opt_name == 'SGD':
            optimizer = t.optim.SGD(
                param_groups,
                lr=base_lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f'Unsupported optimizer `{opt_name}`.')

        quantizer_name = 'TRS quantizer' if using_trs_quantizer else 'quantizer scale'
        logger.info(
            'Created %s optimizer with %s param grouping: main_params=%d, scale_params=%d, '
            'base_lr=%.3e, scale_lr=%.3e',
            opt_name,
            quantizer_name,
            sum(p.numel() for p in main_params),
            sum(p.numel() for p in scale_params),
            base_lr,
            base_lr * scale_lr_factor,
        )
        return optimizer

    if opt_name == 'ADAM':
        optimizer = t.optim.Adam(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    elif opt_name == 'SGD':
        optimizer = t.optim.SGD(
            model.parameters(),
            lr=base_lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(f'Unsupported optimizer `{opt_name}`.')

    logger.info('Created %s optimizer with the original lsq-net parameter grouping.', opt_name)
    return optimizer
