import argparse
import logging
import logging.config
import os
import re
import time

import munch
import yaml


_NUMERIC_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')


def merge_nested_dict(d, other):
    new = dict(d)
    for k, v in other.items():
        if d.get(k, None) is not None and type(v) is dict:
            new[k] = merge_nested_dict(d[k], v)
        else:
            new[k] = v
    return new


def parse_override_value(raw_value):
    value = yaml.safe_load(raw_value)
    if isinstance(value, str) and _NUMERIC_RE.match(raw_value.strip()):
        return float(raw_value)
    return value


def parse_override(override):
    if '=' in override:
        key, raw_value = override.split('=', 1)
    elif ':' in override:
        key, raw_value = override.split(':', 1)
    else:
        raise ValueError('Overrides must use KEY=VALUE or "KEY: VALUE" syntax: %s' % override)

    key_parts = [part.strip() for part in key.strip().split('.')]
    if not key_parts or any(part == '' for part in key_parts):
        raise ValueError('Override key cannot be empty: %s' % override)

    return key_parts, parse_override_value(raw_value.strip())


def set_nested_value(cfg, key_parts, value):
    target = cfg
    for key in key_parts[:-1]:
        current = target.get(key)
        if current is None:
            current = {}
            target[key] = current
        if not isinstance(current, dict):
            raise ValueError(
                'Cannot override %s because %s is not a mapping'
                % ('.'.join(key_parts), key)
            )
        target = current
    target[key_parts[-1]] = value


def get_config(default_file):
    p = argparse.ArgumentParser(description='Learned Step Size Quantization')
    p.add_argument('--name', metavar='EXPERIMENT_NAME',
                   help='override experiment name after merging YAML config files')
    p.add_argument('--set', dest='overrides', action='append', default=[],
                   metavar='KEY=VALUE',
                   help='override a config value after merging YAML files; can be repeated')
    p.add_argument('config_file', metavar='PATH', nargs='+',
                   help='path to a configuration file')
    arg = p.parse_args()

    with open(default_file) as yaml_file:
        cfg = yaml.safe_load(yaml_file)

    for f in arg.config_file:
        if not os.path.isfile(f):
            raise FileNotFoundError('Cannot find a configuration file at', f)
        with open(f) as yaml_file:
            c = yaml.safe_load(yaml_file)
            cfg = merge_nested_dict(cfg, c)

    for override in arg.overrides:
        try:
            key_parts, value = parse_override(override)
            set_nested_value(cfg, key_parts, value)
        except ValueError as exc:
            p.error(str(exc))

    if arg.name is not None:
        cfg['name'] = arg.name

    return munch.munchify(cfg)


def init_logger(experiment_name, output_dir, cfg_file=None):
    time_str = time.strftime("%Y%m%d-%H%M%S")
    exp_full_name = time_str if experiment_name is None else experiment_name + '_' + time_str
    log_dir = output_dir / exp_full_name
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / (exp_full_name + '.log')
    logging.config.fileConfig(cfg_file, defaults={'logfilename': log_file})
    logger = logging.getLogger()
    logger.info('Log file for this run: ' + str(log_file))
    return log_dir
