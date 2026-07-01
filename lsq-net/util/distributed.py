import logging
import os

import torch as t
import torch.distributed as dist


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    return int(value)


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def init_distributed(args):
    distributed_cfg = _cfg_get(args, 'distributed', {}) or {}
    world_size = _env_int('WORLD_SIZE', 1)
    rank = _env_int('RANK', 0)
    local_rank = _env_int('LOCAL_RANK', 0)
    enabled = world_size > 1
    device_id = None

    if enabled:
        if args.device.type != 'cuda':
            raise RuntimeError('DDP requires device.type=cuda.')
        if not t.cuda.is_available():
            raise RuntimeError('DDP requires CUDA, but CUDA is not available.')

        requested_gpus = list(_cfg_get(args.device, 'gpu', []) or [])
        if requested_gpus:
            if local_rank >= len(requested_gpus):
                raise RuntimeError(
                    'LOCAL_RANK=%d but device.gpu only contains %d entries.'
                    % (local_rank, len(requested_gpus))
                )
            device_id = int(requested_gpus[local_rank])
        else:
            device_id = local_rank

        available_gpu = t.cuda.device_count()
        if device_id >= available_gpu:
            raise RuntimeError(
                'GPU device ID %d requested, but only %d devices are available.'
                % (device_id, available_gpu)
            )

        t.cuda.set_device(device_id)
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl', init_method='env://')
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        args.device.gpu = [device_id]

    info = {
        'enabled': enabled,
        'rank': rank,
        'local_rank': local_rank,
        'world_size': world_size,
        'device_id': device_id,
        'sync_batchnorm': bool(_cfg_get(distributed_cfg, 'sync_batchnorm', True)),
    }
    args.distributed = info
    return info


def is_distributed(args=None):
    if args is not None:
        return bool(_cfg_get(_cfg_get(args, 'distributed', None), 'enabled', False))
    return dist.is_available() and dist.is_initialized()


def get_rank(args=None):
    if args is not None:
        return int(_cfg_get(_cfg_get(args, 'distributed', None), 'rank', 0))
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size(args=None):
    if args is not None:
        return int(_cfg_get(_cfg_get(args, 'distributed', None), 'world_size', 1))
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process(args=None):
    return get_rank(args) == 0


def broadcast_object(obj, args=None, src=0):
    if not is_distributed(args):
        return obj
    objects = [obj]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]


def barrier(args=None):
    if is_distributed(args):
        dist.barrier()


def destroy_process_group(args=None):
    if is_distributed(args) and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model):
    while hasattr(model, 'module'):
        model = model.module
    return model


def disable_logging():
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.addHandler(logging.NullHandler())
    root.setLevel(logging.CRITICAL + 1)
