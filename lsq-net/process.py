import logging
import math
import operator
import time
from contextlib import nullcontext

import torch as t
import torch.distributed as dist

from util import AverageMeter

__all__ = ['train', 'validate', 'PerformanceScoreboard']

logger = logging.getLogger()


def _cfg_get(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _amp_cfg(args):
    return _cfg_get(args, 'amp', {})


def amp_enabled(args):
    return bool(_cfg_get(_amp_cfg(args), 'enabled', False)) and args.device.type == 'cuda'


def amp_dtype(args):
    dtype_name = str(_cfg_get(_amp_cfg(args), 'dtype', 'fp16')).lower()
    if dtype_name in {'fp16', 'float16', 'half'}:
        return t.float16
    if dtype_name in {'bf16', 'bfloat16'}:
        return t.bfloat16
    raise ValueError(f'Unsupported AMP dtype `{dtype_name}`. Expected fp16 or bf16.')


def amp_dtype_name(args):
    dtype = amp_dtype(args)
    if dtype == t.float16:
        return 'fp16'
    if dtype == t.bfloat16:
        return 'bf16'
    return str(dtype)


def amp_autocast(args):
    if not amp_enabled(args):
        return nullcontext()
    return t.autocast(device_type=args.device.type, dtype=amp_dtype(args), enabled=True)


def create_amp_scaler(args):
    if not amp_enabled(args):
        return None
    if amp_dtype(args) != t.float16:
        return None
    if not bool(_cfg_get(_amp_cfg(args), 'grad_scaler', True)):
        return None
    return t.cuda.amp.GradScaler(enabled=True)


def _distributed_enabled(args):
    distributed = getattr(args, 'distributed', None)
    if isinstance(distributed, dict):
        enabled = distributed.get('enabled', False)
    else:
        enabled = getattr(distributed, 'enabled', False)
    return bool(enabled) and dist.is_available() and dist.is_initialized()


def _world_size(args):
    if _distributed_enabled(args):
        return dist.get_world_size()
    return 1


def _sync_average_meters(meters, args):
    if not _distributed_enabled(args):
        return

    device = t.device(args.device.type)
    stats = []
    for meter in meters:
        stats.extend([float(meter.sum), float(meter.count)])

    stats_tensor = t.tensor(stats, dtype=t.float64, device=device)
    dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)

    for idx, meter in enumerate(meters):
        meter.sum = stats_tensor[2 * idx].item()
        meter.count = int(stats_tensor[2 * idx + 1].item())
        meter.avg = meter.sum / meter.count if meter.count else 0


def _sync_model_buffers(model, args):
    if not _distributed_enabled(args):
        return

    module = model.module if isinstance(model, t.nn.parallel.DistributedDataParallel) else model
    for buffer in module.buffers():
        if buffer.dtype == t.bool:
            tmp = buffer.to(dtype=t.uint8)
            dist.broadcast(tmp, src=0)
            buffer.copy_(tmp.to(dtype=t.bool))
        else:
            dist.broadcast(buffer, src=0)


def _validation_model(model, args):
    if _distributed_enabled(args) and isinstance(model, t.nn.parallel.DistributedDataParallel):
        _sync_model_buffers(model, args)
        return model.module
    return model


def _to_device(value, device, non_blocking=False):
    if t.is_tensor(value):
        return value.to(device=device, non_blocking=non_blocking)
    if isinstance(value, tuple):
        return tuple(_to_device(v, device, non_blocking) for v in value)
    if isinstance(value, list):
        return [_to_device(v, device, non_blocking) for v in value]
    if isinstance(value, dict):
        return {k: _to_device(v, device, non_blocking) for k, v in value.items()}
    return value


def _move_batch(inputs, targets, args):
    device = t.device(args.device.type)
    non_blocking = bool(_cfg_get(args.dataloader, 'non_blocking', True))
    return (
        _to_device(inputs, device, non_blocking=non_blocking),
        _to_device(targets, device, non_blocking=non_blocking),
    )


class _CudaPrefetchLoader:
    def __init__(self, loader, args):
        self.loader = loader
        self.args = args
        self.device = t.device(args.device.type)
        self.non_blocking = bool(_cfg_get(args.dataloader, 'non_blocking', True))

    def __iter__(self):
        first = True
        stream = t.cuda.Stream(device=self.device)

        for next_inputs, next_targets in self.loader:
            with t.cuda.stream(stream):
                next_inputs = _to_device(next_inputs, self.device, self.non_blocking)
                next_targets = _to_device(next_targets, self.device, self.non_blocking)

            if not first:
                yield inputs, targets
            else:
                first = False

            t.cuda.current_stream(device=self.device).wait_stream(stream)
            inputs, targets = next_inputs, next_targets

        if not first:
            yield inputs, targets


def _maybe_prefetch(loader, args):
    if args.device.type == 'cuda' and bool(_cfg_get(args.dataloader, 'cuda_prefetch', False)):
        return _CudaPrefetchLoader(loader, args)
    return loader


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with t.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # `topk` results may be non-contiguous on newer torch versions.
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def train(train_loader, model, criterion, optimizer, lr_scheduler, epoch, monitors, args, amp_scaler=None):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    local_sample = len(train_loader.sampler)
    total_sample = len(train_loader.dataset) if _distributed_enabled(args) else local_sample
    batch_size = train_loader.batch_size
    steps_per_epoch = math.ceil(local_sample / batch_size)
    if _distributed_enabled(args):
        logger.info(
            'Training: %d samples (%d local samples, %d per mini-batch, %d ranks)',
            total_sample,
            local_sample,
            batch_size,
            _world_size(args),
        )
    else:
        logger.info('Training: %d samples (%d per mini-batch)', total_sample, batch_size)

    model.train()
    end_time = time.time()
    for batch_idx, (inputs, targets) in enumerate(_maybe_prefetch(train_loader, args)):
        data_time.update(time.time() - end_time)
        inputs, targets = _move_batch(inputs, targets, args)

        with amp_autocast(args):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        acc1, acc5 = accuracy(outputs.data, targets.data, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(acc1.item(), inputs.size(0))
        top5.update(acc5.item(), inputs.size(0))

        if lr_scheduler is not None:
            lr_scheduler.step(epoch=epoch, batch=batch_idx)

        optimizer.zero_grad()
        if amp_scaler is not None and amp_scaler.is_enabled():
            amp_scaler.scale(loss).backward()
            amp_scaler.step(optimizer)
            amp_scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_time.update(time.time() - end_time)
        end_time = time.time()

        if (batch_idx + 1) % args.log.print_freq == 0:
            if hasattr(optimizer, 'monitor_values'):
                optimizer_values = optimizer.monitor_values()
            else:
                optimizer_values = {'LR': optimizer.param_groups[0]['lr']}
            for m in monitors:
                m.update(epoch, batch_idx + 1, steps_per_epoch, 'Training', {
                    'Loss': losses,
                    'Top1': top1,
                    'Top5': top5,
                    'DataTime': data_time,
                    'BatchTime': batch_time,
                    **optimizer_values,
                })

    _sync_average_meters([losses, top1, top5], args)
    logger.info('==> Top1: %.3f    Top5: %.3f    Loss: %.3f\n',
                top1.avg, top5.avg, losses.avg)
    return top1.avg, top5.avg, losses.avg


def validate(data_loader, model, criterion, epoch, monitors, args):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    local_sample = len(data_loader.sampler)
    total_sample = len(data_loader.dataset) if _distributed_enabled(args) else local_sample
    batch_size = data_loader.batch_size
    steps_per_epoch = math.ceil(local_sample / batch_size) if local_sample else 0

    if _distributed_enabled(args):
        logger.info(
            'Validation: %d samples (%d local samples, %d per mini-batch, %d ranks)',
            total_sample,
            local_sample,
            batch_size,
            _world_size(args),
        )
    else:
        logger.info('Validation: %d samples (%d per mini-batch)', total_sample, batch_size)

    model.eval()
    eval_model = _validation_model(model, args)
    end_time = time.time()
    for batch_idx, (inputs, targets) in enumerate(_maybe_prefetch(data_loader, args)):
        data_time.update(time.time() - end_time)
        with t.no_grad():
            inputs, targets = _move_batch(inputs, targets, args)

            with amp_autocast(args):
                outputs = eval_model(inputs)
                loss = criterion(outputs, targets)

            acc1, acc5 = accuracy(outputs.data, targets.data, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(acc1.item(), inputs.size(0))
            top5.update(acc5.item(), inputs.size(0))
            batch_time.update(time.time() - end_time)
            end_time = time.time()

            if (batch_idx + 1) % args.log.print_freq == 0:
                for m in monitors:
                    m.update(epoch, batch_idx + 1, steps_per_epoch, 'Validation', {
                        'Loss': losses,
                        'Top1': top1,
                        'Top5': top5,
                        'DataTime': data_time,
                        'BatchTime': batch_time
                    })

    _sync_average_meters([losses, top1, top5], args)
    logger.info('==> Top1: %.3f    Top5: %.3f    Loss: %.3f\n', top1.avg, top5.avg, losses.avg)
    return top1.avg, top5.avg, losses.avg


class PerformanceScoreboard:
    def __init__(self, num_best_scores):
        self.board = list()
        self.num_best_scores = num_best_scores

    def state_dict(self):
        return {
            'board': list(self.board),
            'num_best_scores': self.num_best_scores,
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.num_best_scores = state.get('num_best_scores', self.num_best_scores)
        self.board = list(state.get('board', []))

    def update(self, top1, top5, epoch):
        """ Update the list of top training scores achieved so far, and log the best scores so far"""
        self.board.append({'top1': top1, 'top5': top5, 'epoch': epoch})

        # Keep scoreboard sorted from best to worst, and sort by top1, top5 and epoch
        curr_len = min(self.num_best_scores, len(self.board))
        self.board = sorted(self.board,
                            key=operator.itemgetter('top1', 'top5', 'epoch'),
                            reverse=True)[0:curr_len]
        for idx in range(curr_len):
            score = self.board[idx]
            logger.info('Scoreboard best %d ==> Epoch [%d][Top1: %.3f   Top5: %.3f]',
                        idx + 1, score['epoch'], score['top1'], score['top5'])

    def is_best(self, epoch):
        return self.board[0]['epoch'] == epoch
