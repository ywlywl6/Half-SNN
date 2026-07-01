import os

import numpy as np
import torch as t
import torch.utils.data
import torchvision as tv
from sklearn.model_selection import train_test_split


def __balance_val_split(dataset, val_split=0., seed=0):
    targets = np.array(dataset.targets)
    train_indices, val_indices = train_test_split(
        np.arange(targets.shape[0]),
        test_size=val_split,
        stratify=targets,
        random_state=int(seed),
    )
    train_dataset = t.utils.data.Subset(dataset, indices=train_indices)
    val_dataset = t.utils.data.Subset(dataset, indices=val_indices)
    return train_dataset, val_dataset


def __deterministic_worker_init_fn(worker_id):
    import random
    worker_seed = t.initial_seed() % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def __getattr(cfg, key, default=None):
    return getattr(cfg, key, default)


def __make_generator(seed, offset=0):
    generator = t.Generator()
    generator.manual_seed(int(seed) + int(offset))
    return generator


def __tuple_cfg(cfg, key, default):
    value = __getattr(cfg, key, default)
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError('%s must contain exactly two values' % key)
        return tuple(float(v) for v in value)
    raise ValueError('%s must be a list or tuple' % key)


class DistributedEvalSampler(t.utils.data.Sampler):
    def __init__(self, dataset, num_replicas, rank):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.num_samples = len(range(self.rank, len(self.dataset), self.num_replicas))

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        return self.num_samples


def __loader_kwargs(cfg, worker_init_fn, is_train=False, sampler=None, generator=None):
    workers = int(cfg.workers)
    kwargs = {
        'batch_size': cfg.batch_size,
        'num_workers': workers,
        'pin_memory': bool(__getattr(cfg, 'pin_memory', True)),
        'worker_init_fn': worker_init_fn,
    }

    if is_train:
        kwargs['shuffle'] = sampler is None
        kwargs['drop_last'] = bool(__getattr(cfg, 'drop_last', False))

    if sampler is not None:
        kwargs['sampler'] = sampler

    if generator is not None:
        kwargs['generator'] = generator

    if workers > 0:
        kwargs['persistent_workers'] = bool(__getattr(cfg, 'persistent_workers', False))
        prefetch_factor = __getattr(cfg, 'prefetch_factor', None)
        if prefetch_factor is not None:
            kwargs['prefetch_factor'] = int(prefetch_factor)

    return kwargs


def load_data(cfg, distributed=False, rank=0, world_size=1, seed=0):
    if seed is None:
        seed = 0
    if cfg.val_split < 0 or cfg.val_split >= 1:
        raise ValueError('val_split should be in the range of [0, 1) but got %.3f' % cfg.val_split)

    tv_normalize = tv.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                           std=[0.229, 0.224, 0.225])
    if cfg.dataset == 'imagenet':
        crop_scale = __tuple_cfg(cfg, 'random_resized_crop_scale', (0.08, 1.0))
        crop_ratio = __tuple_cfg(cfg, 'random_resized_crop_ratio', (3.0 / 4.0, 4.0 / 3.0))
        train_transform = tv.transforms.Compose([
            tv.transforms.RandomResizedCrop(224, scale=crop_scale, ratio=crop_ratio),
            tv.transforms.RandomHorizontalFlip(),
            tv.transforms.ToTensor(),
            tv_normalize
        ])
        val_transform = tv.transforms.Compose([
            tv.transforms.Resize(256),
            tv.transforms.CenterCrop(224),
            tv.transforms.ToTensor(),
            tv_normalize
        ])

        train_set = tv.datasets.ImageFolder(
            root=os.path.join(cfg.path, 'train'), transform=train_transform)
        test_set = tv.datasets.ImageFolder(
            root=os.path.join(cfg.path, 'val'), transform=val_transform)

    elif cfg.dataset == 'cifar10':
        train_transform = tv.transforms.Compose([
            tv.transforms.RandomHorizontalFlip(),
            tv.transforms.RandomCrop(32, 4),
            tv.transforms.ToTensor(),
            tv_normalize
        ])
        val_transform = tv.transforms.Compose([
            tv.transforms.ToTensor(),
            tv_normalize
        ])

        train_set = tv.datasets.CIFAR10(cfg.path, train=True, transform=train_transform, download=True)
        test_set = tv.datasets.CIFAR10(cfg.path, train=False, transform=val_transform, download=True)

    else:
        raise ValueError('load_data does not support dataset %s' % cfg.dataset)

    if cfg.val_split != 0:
        train_set, val_set = __balance_val_split(train_set, cfg.val_split, seed=seed)
    else:
        # In this case, use the test set for validation
        val_set = test_set

    worker_init_fn = None
    train_generator = None
    val_generator = None
    test_generator = None
    if cfg.deterministic:
        worker_init_fn = __deterministic_worker_init_fn
        train_generator = __make_generator(seed, 0)
        val_generator = __make_generator(seed, 1)
        test_generator = __make_generator(seed, 2)

    train_sampler = None
    val_sampler = None
    test_sampler = None
    if distributed:
        train_sampler = t.utils.data.distributed.DistributedSampler(
            train_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(seed),
            drop_last=bool(__getattr(cfg, 'drop_last', False)),
        )
        val_sampler = DistributedEvalSampler(val_set, num_replicas=world_size, rank=rank)
        test_sampler = DistributedEvalSampler(test_set, num_replicas=world_size, rank=rank)

    train_loader = t.utils.data.DataLoader(
        train_set, **__loader_kwargs(
            cfg, worker_init_fn, is_train=True, sampler=train_sampler, generator=train_generator))
    val_loader = t.utils.data.DataLoader(
        val_set, **__loader_kwargs(cfg, worker_init_fn, sampler=val_sampler, generator=val_generator))
    test_loader = t.utils.data.DataLoader(
        test_set, **__loader_kwargs(cfg, worker_init_fn, sampler=test_sampler, generator=test_generator))

    return train_loader, val_loader, test_loader
