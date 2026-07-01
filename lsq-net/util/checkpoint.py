import logging
import os

import torch as t

from .distributed import unwrap_model

logger = logging.getLogger()


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def _to_plain_data(value):
    if isinstance(value, dict):
        return {str(k): _to_plain_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_data(v) for v in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return value


def _effective_activation_levels(args):
    quan = _cfg_get(args, 'quan', {})
    act_cfg = _cfg_get(quan, 'act', {})
    level = _cfg_get(act_cfg, 'level', None)
    if level is not None:
        return int(level)
    bit = _cfg_get(act_cfg, 'bit', None)
    if bit is None:
        return None
    return 2 ** int(bit)


def _weight_bits(args):
    quan = _cfg_get(args, 'quan', {})
    weight_cfg = _cfg_get(quan, 'weight', {})
    bit = _cfg_get(weight_cfg, 'bit', None)
    if bit is None:
        return None
    return int(bit)


def _adapt_state_dict_keys(state_dict, model):
    model_keys = list(model.state_dict().keys())
    checkpoint_keys = list(state_dict.keys())
    if not model_keys or not checkpoint_keys:
        return state_dict

    model_has_module = all(key.startswith('module.') for key in model_keys)
    checkpoint_has_module = all(key.startswith('module.') for key in checkpoint_keys)

    adapted = state_dict
    while checkpoint_has_module and not model_has_module:
        adapted = {key[len('module.'):]: value for key, value in adapted.items()}
        checkpoint_keys = list(adapted.keys())
        checkpoint_has_module = all(key.startswith('module.') for key in checkpoint_keys)

    if model_has_module and not checkpoint_has_module:
        adapted = {'module.' + key: value for key, value in adapted.items()}

    return adapted


def save_checkpoint(
    epoch,
    arch,
    model,
    extras=None,
    is_best=None,
    name=None,
    output_dir='.',
    optimizer=None,
    amp_scaler=None,
):
    """Save a pyTorch training checkpoint
    Args:
        epoch: current epoch number
        arch: name of the network architecture/topology
        model: a pyTorch model
        extras: optional dict with additional user-defined data to be saved in the checkpoint.
            Will be saved under the key 'extras'
        is_best: If true, will save a copy of the checkpoint with the suffix 'best'
        name: the name of the checkpoint file
        output_dir: directory in which to save the checkpoint
    """
    if not os.path.isdir(output_dir):
        raise IOError('Checkpoint directory does not exist at', os.path.abspath(dir))

    if extras is None:
        extras = {}
    if not isinstance(extras, dict):
        raise TypeError('extras must be either a dict or None')

    filename = 'checkpoint.pth.tar' if name is None else name + '_checkpoint.pth.tar'
    filepath = os.path.join(output_dir, filename)
    filename_best = 'best.pth.tar' if name is None else name + '_best.pth.tar'
    filepath_best = os.path.join(output_dir, filename_best)

    checkpoint = {
        'epoch': epoch,
        'state_dict': unwrap_model(model).state_dict(),
        'arch': arch,
        'extras': extras,
    }
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
    if amp_scaler is not None:
        checkpoint['amp_scaler'] = amp_scaler.state_dict()

    msg = 'Saving checkpoint to:\n'
    msg += '             Current: %s\n' % filepath
    t.save(checkpoint, filepath)
    if is_best:
        msg += '                Best: %s\n' % filepath_best
        t.save(checkpoint, filepath_best)
    logger.info(msg)


def save_reconstruction_checkpoint(
    epoch,
    arch,
    model,
    args,
    metrics=None,
    name=None,
    output_dir='.',
):
    if not os.path.isdir(output_dir):
        raise IOError('Checkpoint directory does not exist at', os.path.abspath(output_dir))

    recon_dir = os.path.join(output_dir, 'recon')
    os.makedirs(recon_dir, exist_ok=True)

    filename = 'best_recon.pt' if name is None else name + '_best_recon.pt'
    filepath = os.path.join(recon_dir, filename)

    checkpoint = {
        'format_version': 1,
        'checkpoint_type': 'lsq_quant_model_reconstruction',
        'arch': arch,
        'epoch': epoch,
        'metrics': _to_plain_data(metrics or {}),
        'n_bits_w': _weight_bits(args),
        'n_levels_a': _effective_activation_levels(args),
        'quan': _to_plain_data(_cfg_get(args, 'quan', {})),
        'config': _to_plain_data(args),
        'state_dict': unwrap_model(model).state_dict(),
    }
    t.save(checkpoint, filepath)
    logger.info('Saving best reconstruction checkpoint to:\n                Recon: %s', filepath)
    return filepath


def load_checkpoint(model, chkp_file, model_device=None, strict=False, lean=False):
    """Load a pyTorch training checkpoint.
    Args:
        model: the pyTorch model to which we will load the parameters.  You can
        specify model=None if the checkpoint contains enough metadata to infer
        the model.  The order of the arguments is misleading and clunky, and is
        kept this way for backward compatibility.
        chkp_file: the checkpoint file
        lean: if set, read into model only 'state_dict' field
        model_device [str]: if set, call model.to($model_device)
                This should be set to either 'cpu' or 'cuda'.
    :returns: updated model, optimizer, start_epoch
    """
    if not os.path.isfile(chkp_file):
        raise IOError('Cannot find a checkpoint at', chkp_file)

    checkpoint = t.load(chkp_file, map_location=lambda storage, loc: storage)

    if 'state_dict' not in checkpoint:
        raise ValueError('Checkpoint must contain model parameters')

    extras = checkpoint.get('extras', None)
    if extras is None:
        extras = {}
    elif not isinstance(extras, dict):
        raise TypeError('Checkpoint extras must be a dict when present')

    if 'optimizer' in checkpoint:
        extras = dict(extras)
        extras['_optimizer_state_dict'] = checkpoint['optimizer']
    if 'amp_scaler' in checkpoint:
        extras = dict(extras)
        extras['_amp_scaler_state_dict'] = checkpoint['amp_scaler']

    arch = checkpoint.get('arch', '_nameless_')

    checkpoint_epoch = checkpoint.get('epoch', None)
    start_epoch = checkpoint_epoch + 1 if checkpoint_epoch is not None else 0

    state_dict = _adapt_state_dict_keys(checkpoint['state_dict'], model)
    anomalous_keys = model.load_state_dict(state_dict, strict)
    if anomalous_keys:
        missing_keys, unexpected_keys = anomalous_keys
        if unexpected_keys:
            logger.warning("The loaded checkpoint (%s) contains %d unexpected state keys" %
                           (chkp_file, len(unexpected_keys)))
        if missing_keys:
            raise ValueError("The loaded checkpoint (%s) is missing %d state keys" %
                             (chkp_file, len(missing_keys)))

    if model_device is not None:
        model.to(model_device)

    if lean:
        logger.info("Loaded checkpoint %s model (next epoch %d) from %s", arch, 0, chkp_file)
        return model, 0, None
    else:
        logger.info("Loaded checkpoint %s model (next epoch %d) from %s", arch, start_epoch, chkp_file)
        return model, start_epoch, extras
