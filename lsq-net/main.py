import logging
import csv
import time
from pathlib import Path

import torch as t
import yaml

import process
import quan
import util
from model import create_model


def append_epoch_metrics(csv_path, stage, epoch, train_metrics=None, val_metrics=None, epoch_time_sec=None):
    fieldnames = [
        'stage',
        'epoch',
        'epoch_time_sec',
        'train_top1',
        'train_top5',
        'train_loss',
        'val_top1',
        'val_top5',
        'val_loss',
    ]

    row = {field: '' for field in fieldnames}
    row['stage'] = stage
    row['epoch'] = epoch
    if epoch_time_sec is not None:
        row['epoch_time_sec'] = f'{epoch_time_sec:.3f}'

    if train_metrics is not None:
        row['train_top1'], row['train_top5'], row['train_loss'] = train_metrics
    if val_metrics is not None:
        row['val_top1'], row['val_top5'], row['val_loss'] = val_metrics

    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def setup_single_process_device(args, logger):
    if args.device.type == 'cpu' or not t.cuda.is_available() or args.device.gpu == []:
        args.device.gpu = []
        return

    available_gpu = t.cuda.device_count()
    for dev_id in args.device.gpu:
        if dev_id >= available_gpu:
            logger.error('GPU device ID {0} requested, but only {1} devices available'
                         .format(dev_id, available_gpu))
            exit(1)
    # Set default device in case the first one on the list
    t.cuda.set_device(args.device.gpu[0])


def log_dataset_size(logger, args, train_loader, val_loader, test_loader):
    if util.is_distributed(args):
        logger.info(
            'Dataset `%s` size:'
            '\n          Training Set = %d global / %d local (%d local batches)'
            '\n        Validation Set = %d global / %d local (%d local batches)'
            '\n              Test Set = %d global / %d local (%d local batches)' % (
                args.dataloader.dataset,
                len(train_loader.dataset),
                len(train_loader.sampler),
                len(train_loader),
                len(val_loader.dataset),
                len(val_loader.sampler),
                len(val_loader),
                len(test_loader.dataset),
                len(test_loader.sampler),
                len(test_loader),
            )
        )
    else:
        logger.info('Dataset `%s` size:' % args.dataloader.dataset +
                    '\n          Training Set = %d (%d)' % (len(train_loader.sampler), len(train_loader)) +
                    '\n        Validation Set = %d (%d)' % (len(val_loader.sampler), len(val_loader)) +
                    '\n              Test Set = %d (%d)' % (len(test_loader.sampler), len(test_loader)))


def reject_unsupported_ddp_optimizer(args):
    opt_name = str(args.optimizer.get('name', 'SGD')).upper()
    if util.is_distributed(args) and opt_name in {'SGDT', 'ADAMT'}:
        raise ValueError(
            'DDP currently supports TRS quantizers with SGD/Adam, but not '
            'the TRS optimizers SGDT/AdamT.'
        )


def main():
    script_dir = Path.cwd()
    args = util.get_config(default_file=script_dir / 'config.yaml')
    util.configure_reproducibility_env(args)
    util.init_distributed(args)

    output_dir = script_dir / args.output_dir
    if util.is_main_process(args):
        output_dir.mkdir(exist_ok=True)
        log_dir = util.init_logger(args.name, output_dir, script_dir / 'logging.conf')
        log_dir_str = str(log_dir)
    else:
        util.disable_logging()
        log_dir_str = None

    log_dir = Path(util.broadcast_object(log_dir_str, args))
    logger = logging.getLogger()

    if util.is_distributed(args):
        logger.info(
            'DDP enabled: rank=%d local_rank=%d world_size=%d device=%s',
            util.get_rank(args),
            args.distributed['local_rank'],
            util.get_world_size(args),
            args.device.gpu[0],
        )
    else:
        setup_single_process_device(args, logger)

    util.set_reproducibility(args, logger)
    reject_unsupported_ddp_optimizer(args)

    metrics_csv_path = log_dir / 'epoch_metrics.csv'
    if util.is_main_process(args):
        with open(log_dir / "args.yaml", "w") as yaml_file:  # dump experiment config
            yaml.safe_dump(args, yaml_file)
        pymonitor = util.ProgressMonitor(logger)
        tbmonitor = util.TensorBoardMonitor(logger, log_dir)
        monitors = [pymonitor, tbmonitor]
    else:
        tbmonitor = None
        monitors = []

    # Initialize data loader
    train_loader, val_loader, test_loader = util.load_data(
        args.dataloader,
        distributed=util.is_distributed(args),
        rank=util.get_rank(args),
        world_size=util.get_world_size(args),
        seed=util.get_seed(args),
    )
    log_dataset_size(logger, args, train_loader, val_loader, test_loader)

    # Create the model
    if util.is_distributed(args) and not util.is_main_process(args):
        util.barrier(args)
    model = create_model(args)
    if util.is_distributed(args) and util.is_main_process(args):
        util.barrier(args)

    modules_to_replace = quan.find_modules_to_quantize(model, args.quan)
    model = quan.replace_module_by_names(model, modules_to_replace)
    model = quan.insert_final_act_quantizer(model, args.quan)
    logger.info('Inserted quantizers into the original model')

    add_graph = bool(args.log.get('add_graph', True))
    if add_graph and tbmonitor is not None and not quan.has_runtime_init_quantizer(model):
        tbmonitor.writer.add_graph(model, input_to_model=train_loader.dataset[0][0].unsqueeze(0))
    elif add_graph and util.is_main_process(args):
        logger.info('Skip TensorBoard graph tracing because quantizers keep mutable runtime state.')

    model.to(args.device.type)

    start_epoch = 0
    resume_extras = {}
    if args.resume.path:
        model, start_epoch, resume_extras = util.load_checkpoint(
            model, args.resume.path, args.device.type, lean=args.resume.lean)
        if resume_extras is None:
            resume_extras = {}

    quan.reset_trs_state(model)

    if util.is_distributed(args):
        sync_batchnorm = bool(args.distributed.get('sync_batchnorm', True))
        if sync_batchnorm:
            try:
                from timm.layers.norm_act import convert_sync_batchnorm
            except ImportError:
                convert_sync_batchnorm = t.nn.SyncBatchNorm.convert_sync_batchnorm
            model = convert_sync_batchnorm(model)
            logger.info('Converted BatchNorm layers to SyncBatchNorm for DDP training.')
        else:
            logger.info('Using per-rank BatchNorm for DDP training.')
        model = t.nn.parallel.DistributedDataParallel(
            model,
            device_ids=args.device.gpu,
            output_device=args.device.gpu[0],
            broadcast_buffers=True,
        )
    elif args.device.gpu and not args.dataloader.serialized:
        model = t.nn.DataParallel(model, device_ids=args.device.gpu)

    # Define loss function (criterion) and optimizer
    criterion = t.nn.CrossEntropyLoss().to(args.device.type)

    optimizer = util.create_optimizer(args, model)
    lr_scheduler = util.lr_scheduler(optimizer,
                                     batch_size=train_loader.batch_size,
                                     num_samples=len(train_loader.sampler),
                                     **args.lr_scheduler)
    if args.resume.path and not args.resume.lean:
        optimizer_state = resume_extras.get('_optimizer_state_dict')
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            logger.info('Restored optimizer state from checkpoint: %s', args.resume.path)
        else:
            logger.warning('Checkpoint %s does not contain optimizer state; optimizer was reinitialized.',
                           args.resume.path)
        if lr_scheduler is not None:
            lr_scheduler.step(epoch=start_epoch, batch=0)
            logger.info(
                'Aligned LR scheduler to resumed epoch %d batch 0 with base lr from config: %s',
                start_epoch,
                lr_scheduler.base_lr,
            )
    logger.info(('Optimizer: %s' % optimizer).replace('\n', '\n' + ' ' * 11))
    logger.info('LR scheduler: %s\n' % lr_scheduler)

    amp_scaler = process.create_amp_scaler(args)
    if process.amp_enabled(args):
        logger.info(
            'AMP enabled: dtype=%s, grad_scaler=%s, quantizer arithmetic=fp32',
            process.amp_dtype_name(args),
            amp_scaler is not None and amp_scaler.is_enabled(),
        )
    else:
        logger.info('AMP disabled.')
    if args.resume.path and not args.resume.lean:
        amp_scaler_state = resume_extras.get('_amp_scaler_state_dict')
        if amp_scaler is not None and amp_scaler_state is not None:
            amp_scaler.load_state_dict(amp_scaler_state)
            logger.info('Restored AMP GradScaler state from checkpoint: %s', args.resume.path)

    perf_scoreboard = process.PerformanceScoreboard(args.log.num_best_scores)
    if args.resume.path and not args.resume.lean:
        perf_scoreboard.load_state_dict(resume_extras.get('scoreboard'))
        if perf_scoreboard.board:
            logger.info('Restored scoreboard with %d entries from checkpoint.', len(perf_scoreboard.board))

    if args.eval:
        process.validate(test_loader, model, criterion, -1, monitors, args)
    else:  # training
        resume_eval_on_load = bool(args.resume.path and args.resume.get('eval_on_load', False))
        if args.resume.path and not resume_eval_on_load:
            logger.info(
                'Skip resume checkpoint evaluation; set resume.eval_on_load=true to validate '
                'the loaded checkpoint before continuing training.'
            )
        should_eval_pretrained = bool(
            resume_eval_on_load
            or (not args.resume.path and (args.pre_trained or args.get('pre_trained_path')))
        )
        skip_pretrained_eval = (
            should_eval_pretrained
            and not args.resume.path
            and quan.has_uninitialized_train_only_quantizer(model)
        )
        if skip_pretrained_eval:
            logger.info(
                'Skip pre-trained model evaluation because train-only quantizer scales are '
                'initialized on the first training batch.'
            )
        elif should_eval_pretrained:
            logger.info('>>>>>>>> Epoch -1 (pre-trained model evaluation)')
            top1, top5, _ = process.validate(val_loader, model, criterion,
                                             start_epoch - 1, monitors, args)
            if util.is_main_process(args):
                append_epoch_metrics(
                    metrics_csv_path,
                    stage='pretrained_val',
                    epoch=start_epoch - 1,
                    val_metrics=(top1, top5, _),
                )
            perf_scoreboard.update(top1, top5, start_epoch - 1)
            util.barrier(args)
        for epoch in range(start_epoch, args.epochs):
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            logger.info('>>>>>>>> Epoch %3d' % epoch)
            epoch_start_time = time.perf_counter()
            t_top1, t_top5, t_loss = process.train(train_loader, model, criterion, optimizer,
                                                   lr_scheduler, epoch, monitors, args,
                                                   amp_scaler=amp_scaler)
            v_top1, v_top5, v_loss = process.validate(val_loader, model, criterion, epoch, monitors, args)
            epoch_time_sec = time.perf_counter() - epoch_start_time

            perf_scoreboard.update(v_top1, v_top5, epoch)
            is_best = perf_scoreboard.is_best(epoch)

            if util.is_main_process(args):
                append_epoch_metrics(
                    metrics_csv_path,
                    stage='epoch',
                    epoch=epoch,
                    train_metrics=(t_top1, t_top5, t_loss),
                    val_metrics=(v_top1, v_top5, v_loss),
                    epoch_time_sec=epoch_time_sec,
                )

                for split, (top1, top5, loss) in {
                    'train': (t_top1, t_top5, t_loss),
                    'val': (v_top1, v_top5, v_loss),
                }.items():
                    tbmonitor.writer.add_scalar('Top1/%s' % split, top1, epoch)
                    tbmonitor.writer.add_scalar('Top5/%s' % split, top5, epoch)
                    tbmonitor.writer.add_scalar('Loss/%s' % split, loss, epoch)
                tbmonitor.writer.add_scalar('EpochTimeSec', epoch_time_sec, epoch)

                util.save_checkpoint(
                    epoch,
                    args.arch,
                    model,
                    {
                        'top1': v_top1,
                        'top5': v_top5,
                        'scoreboard': perf_scoreboard.state_dict(),
                    },
                    is_best,
                    args.name,
                    log_dir,
                    optimizer=optimizer,
                    amp_scaler=amp_scaler,
                )
                if is_best:
                    util.save_reconstruction_checkpoint(
                        epoch,
                        args.arch,
                        model,
                        args,
                        metrics={'top1': v_top1, 'top5': v_top5, 'loss': v_loss},
                        name=args.name,
                        output_dir=log_dir,
                    )
            util.barrier(args)

        logger.info('>>>>>>>> Epoch -1 (final model evaluation)')
        top1, top5, loss = process.validate(test_loader, model, criterion, -1, monitors, args)
        if util.is_main_process(args):
            append_epoch_metrics(
                metrics_csv_path,
                stage='final_test',
                epoch=-1,
                val_metrics=(top1, top5, loss),
            )

    if tbmonitor is not None:
        tbmonitor.writer.close()  # close the TensorBoard
    logger.info('Program completed successfully ... exiting ...')
    logger.info('If you have any questions or suggestions, please visit: github.com/zhutmost/lsq-net')
    util.destroy_process_group(args)


if __name__ == "__main__":
    main()
