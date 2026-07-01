import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets


def _build_transform(input_size: int, is_train: bool):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        normalize,
    ])


def _resolve_cali_split(data_path: str, cali_split: str) -> str:
    train_dir = os.path.join(data_path, 'train')
    val_dir = os.path.join(data_path, 'val')
    if cali_split == 'auto':
        if os.path.isdir(train_dir):
            return 'train'
        if os.path.isdir(val_dir):
            return 'val'
        raise FileNotFoundError('Neither train nor val split exists under {}'.format(data_path))
    split_dir = os.path.join(data_path, cali_split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError('Missing ImageNet split: {}'.format(split_dir))
    return cali_split


def build_imagenet_data(
    data_path: str = '',
    input_size: int = 224,
    batch_size: int = 64,
    workers: int = 4,
    cali_split: str = 'auto',
):
    print('==> Using Pytorch Dataset')
    valdir = os.path.join(data_path, 'val')
    if not os.path.isdir(valdir):
        raise FileNotFoundError('Missing ImageNet validation split: {}'.format(valdir))

    cali_split = _resolve_cali_split(data_path, cali_split)
    cali_dir = os.path.join(data_path, cali_split)
    cali_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(cali_dir, _build_transform(input_size, is_train=(cali_split == 'train'))),
        batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(valdir, _build_transform(input_size, is_train=False)),
        batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True)
    return cali_loader, val_loader, cali_split
