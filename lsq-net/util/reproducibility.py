import os
import random

import numpy as np
import torch as t


def _cfg_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except (AttributeError, KeyError):
        return default


def reproducibility_cfg(args):
    return _cfg_get(args, 'reproducibility', {})


def get_seed(args, default=0):
    cfg = reproducibility_cfg(args)
    seed = _cfg_get(cfg, 'seed', default)
    if seed is None:
        return None
    return int(seed)


def configure_reproducibility_env(args):
    cfg = reproducibility_cfg(args)
    workspace_config = _cfg_get(cfg, 'cublas_workspace_config', ':4096:8')
    if workspace_config:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', str(workspace_config))


def set_reproducibility(args, logger=None):
    cfg = reproducibility_cfg(args)
    seed = get_seed(args)
    if seed is None:
        if logger is not None:
            logger.info('Reproducibility seed is disabled.')
        return

    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed(seed)
        t.cuda.manual_seed_all(seed)

    cudnn_benchmark = bool(_cfg_get(cfg, 'cudnn_benchmark', False))
    cudnn_deterministic = bool(_cfg_get(cfg, 'cudnn_deterministic', True))
    t.backends.cudnn.benchmark = cudnn_benchmark
    t.backends.cudnn.deterministic = cudnn_deterministic

    use_deterministic_algorithms = bool(_cfg_get(cfg, 'use_deterministic_algorithms', False))
    warn_only = bool(_cfg_get(cfg, 'warn_only', True))
    t.use_deterministic_algorithms(use_deterministic_algorithms, warn_only=warn_only)

    if logger is not None:
        logger.info(
            'Reproducibility: seed=%d, cudnn.benchmark=%s, cudnn.deterministic=%s, '
            'deterministic_algorithms=%s, warn_only=%s, CUBLAS_WORKSPACE_CONFIG=%s',
            seed,
            t.backends.cudnn.benchmark,
            t.backends.cudnn.deterministic,
            use_deterministic_algorithms,
            warn_only,
            os.environ.get('CUBLAS_WORKSPACE_CONFIG', ''),
        )
