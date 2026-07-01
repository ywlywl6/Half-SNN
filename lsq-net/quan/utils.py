import logging

from .func import *
from .quantizer import *


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def _explicitly_disables_quantizer(this_cfg):
    if this_cfg is None:
        return False
    if 'bit' not in this_cfg or this_cfg['bit'] is not None:
        return False
    return 'level' not in this_cfg or this_cfg['level'] is None


def quantizer(default_cfg, this_cfg=None, allow_level=False, group_count=None):
    target_cfg = dict(default_cfg)
    explicit_disable = _explicitly_disables_quantizer(this_cfg)
    if this_cfg is not None:
        for k, v in this_cfg.items():
            target_cfg[k] = v

    if explicit_disable or not allow_level:
        target_cfg.pop('level', None)

    target_cfg.pop('placement', None)
    target_cfg.pop('per_group', None)

    enabled = target_cfg.pop('enabled', True)
    if not enabled:
        return IdentityQuan()

    has_level = allow_level and target_cfg.get('level') is not None

    if target_cfg['bit'] is None and not has_level:
        q = IdentityQuan
    elif target_cfg['mode'] == 'lsq':
        q = LsqQuan
    elif target_cfg['mode'] == 'trs':
        q = TrsQuan
    elif target_cfg['mode'] == 'fast_snn':
        q = FastSnnActQuan
    else:
        raise ValueError('Cannot find quantizer `%s`', target_cfg['mode'])

    target_cfg.pop('mode')
    if q is not LsqQuan:
        target_cfg.pop('init_mode', None)
        target_cfg.pop('init_on_forward', None)
        target_cfg.pop('init_only_on_training', None)
    if group_count is not None:
        if q is not TrsQuan:
            raise ValueError('Group-wise activation quantization currently supports TRS only.')
        target_cfg['group_count'] = group_count
    return q(**target_cfg)


def _is_ms_downsample_conv(model, name):
    return (
        getattr(model, 'is_lsq_ms_resnet', False)
        or getattr(model, 'is_lsq_regnet_ms', False)
    ) and '.downsample.' in name


def _is_regnet_ms_non_relu_consumer(model, name):
    return getattr(model, 'is_lsq_regnet_ms', False) and (
        name in {'stem.conv', 'head.fc'} or '.downsample.' in name
    )


def _activation_group_count(module, quan_scheduler, act_cfg):
    if not bool(_cfg_get(quan_scheduler.act, 'per_group', False)):
        return None
    if _explicitly_disables_quantizer(act_cfg):
        return None
    if _cfg_get(quan_scheduler.act, 'mode') != 'trs':
        raise ValueError('Group-wise activation quantization currently supports TRS only.')
    if _cfg_get(quan_scheduler.weight, 'bit') is not None:
        raise ValueError('Group-wise activation quantization currently supports FP weights only.')
    if not isinstance(module, t.nn.Conv2d):
        return None
    if int(module.groups) <= 1:
        return None
    return int(module.groups)


def _uses_regnet_relu_activation_placement(model, quan_scheduler):
    if not getattr(model, 'is_lsq_regnet', False):
        return False
    if _cfg_get(quan_scheduler.act, 'placement') != 'relu':
        return False
    raise ValueError(
        'RegNet ReLU activation placement is unsafe with the current residual '
        'shortcut/add implementation. Use quan.act.placement=consumer.'
    )


def _is_nontrivial_activation(module):
    return not isinstance(module, t.nn.Identity)


def _append_activation_quantizer(parent, attr_name, quantizer_module):
    act = getattr(parent, attr_name)
    if not _is_nontrivial_activation(act):
        return False
    if isinstance(act, t.nn.Sequential):
        if any(getattr(child, 'is_trs_quantizer', False) for child in act.modules()):
            return False
        children = list(act.children())
        setattr(parent, attr_name, t.nn.Sequential(*children, quantizer_module))
    else:
        setattr(parent, attr_name, t.nn.Sequential(act, quantizer_module))
    return True


def _make_relu_activation_quantizer(quan_scheduler, group_count=None):
    quant = quantizer(
        quan_scheduler.act,
        allow_level=True,
        group_count=group_count,
    )
    if getattr(quant, 'is_trs_quantizer', False):
        quant.init_only_on_training = True
    return quant


def _conv_groups(module):
    conv = getattr(module, 'conv', None)
    return int(getattr(conv, 'groups', 1))


def _append_conv_norm_act_quantizer(module, quan_scheduler, group_count=None):
    bn = getattr(module, 'bn', None)
    if bn is None or not hasattr(bn, 'act'):
        return False
    quant = _make_relu_activation_quantizer(quan_scheduler, group_count=group_count)
    return _append_activation_quantizer(bn, 'act', quant)


def insert_regnet_relu_activation_quantizers(model, quan_scheduler):
    """Insert producer-side TRS activation quantizers for RegNetX-style blocks."""
    if not _uses_regnet_relu_activation_placement(model, quan_scheduler):
        return model

    inserted = 0
    if hasattr(model, 'stem'):
        inserted += int(_append_conv_norm_act_quantizer(model.stem, quan_scheduler))

    use_group_scale = bool(_cfg_get(quan_scheduler.act, 'per_group', False))
    for module in model.modules():
        if not all(hasattr(module, name) for name in ('conv1', 'conv2', 'conv3', 'act3')):
            continue

        conv2_groups = _conv_groups(module.conv2)
        conv1_group_count = conv2_groups if use_group_scale and conv2_groups > 1 else None
        inserted += int(_append_conv_norm_act_quantizer(
            module.conv1,
            quan_scheduler,
            group_count=conv1_group_count,
        ))
        inserted += int(_append_conv_norm_act_quantizer(module.conv2, quan_scheduler))
        inserted += int(_append_activation_quantizer(
            module,
            'act3',
            _make_relu_activation_quantizer(quan_scheduler),
        ))

    logging.info(
        'Inserted %d producer-side RegNet ReLU activation quantizer(s); per_group=%s',
        inserted,
        use_group_scale,
    )
    return model


def insert_final_act_quantizer(model, quan_scheduler):
    if _uses_regnet_relu_activation_placement(model, quan_scheduler):
        return insert_regnet_relu_activation_quantizers(model, quan_scheduler)

    if not hasattr(model, 'set_final_act_quantizer'):
        return model

    final_act_cfg = getattr(quan_scheduler, 'final_act', None)
    target_cfg = dict(quan_scheduler.act)
    if final_act_cfg is not None:
        for k, v in final_act_cfg.items():
            target_cfg[k] = v

    if target_cfg['mode'] not in {'lsq', 'trs', 'fast_snn'}:
        return model

    final_act_quantizer = quantizer(quan_scheduler.act, final_act_cfg, allow_level=True)
    if getattr(final_act_quantizer, 'is_trs_quantizer', False):
        final_act_quantizer.init_only_on_training = True
    model.set_final_act_quantizer(final_act_quantizer)
    return model


def insert_lsq_final_act_quantizer(model, quan_scheduler):
    return insert_final_act_quantizer(model, quan_scheduler)


def find_modules_to_quantize(model, quan_scheduler):
    replaced_modules = dict()
    regnet_relu_placement = _uses_regnet_relu_activation_placement(model, quan_scheduler)
    for name, module in model.named_modules():
        if type(module) in QuanModuleMapping.keys():
            weight_cfg = None
            act_cfg = None
            if name in quan_scheduler.excepts:
                weight_cfg = quan_scheduler.excepts[name].weight
                act_cfg = quan_scheduler.excepts[name].act
            if _is_ms_downsample_conv(model, name) or _is_regnet_ms_non_relu_consumer(model, name):
                act_cfg = {'bit': None}
            if regnet_relu_placement:
                act_cfg = {'bit': None}
            act_group_count = None if regnet_relu_placement else _activation_group_count(
                module,
                quan_scheduler,
                act_cfg,
            )

            replaced_modules[name] = QuanModuleMapping[type(module)](
                module,
                quan_w_fn=quantizer(quan_scheduler.weight, weight_cfg),
                quan_a_fn=quantizer(
                    quan_scheduler.act,
                    act_cfg,
                    allow_level=True,
                    group_count=act_group_count,
                )
            )
        elif name in quan_scheduler.excepts:
            logging.warning('Cannot find module %s in the model, skip it' % name)

    return replaced_modules


def replace_module_by_names(model, modules_to_replace):
    def helper(child: t.nn.Module):
        for n, c in child.named_children():
            if type(c) in QuanModuleMapping.keys():
                for full_name, m in model.named_modules():
                    if c is m:
                        child.add_module(n, modules_to_replace.pop(full_name))
                        break
            else:
                helper(c)

    helper(model)
    return model
