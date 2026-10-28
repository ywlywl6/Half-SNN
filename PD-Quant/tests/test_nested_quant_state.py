import importlib

import pytest
import torch
import torch.nn as nn

from quant.quant_block import (
    BaseQuantBlock,
    QuantBasicBlock,
    QuantCifarPreActBasicBlock,
    QuantMSPreActBasicBlock,
    QuantMSPreActBottleneck,
)
from quant.quant_layer import QuantModule


BLOCK_TYPES = [
    QuantBasicBlock,
    QuantCifarPreActBasicBlock,
    QuantMSPreActBasicBlock,
    QuantMSPreActBottleneck,
]


def make_block(block_type):
    source = nn.Module()
    for index in range(1, 4):
        conv = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.ones_(conv.weight)
        setattr(source, f'conv{index}', conv)
        setattr(source, f'bn{index}', nn.Identity())
        setattr(source, f'act{index}', nn.ReLU())
        setattr(source, f'relu{index}', nn.ReLU())
    source.downsample = None
    source.shortcut = nn.Sequential()
    block = block_type(source, act_quant_params={'n_levels': 5, 'leaf_param': True})
    # Keep 0.4 exactly representable at the convolution quantizers, so changes
    # in output expose the block's own output/entry quantization independently.
    for module in block.modules():
        if isinstance(module, QuantModule):
            module.act_quantizer.delta = 0.1
    return block.eval()


@pytest.mark.parametrize('block_type', BLOCK_TYPES)
@pytest.mark.parametrize('reconstruction', ['block', 'layer'])
@pytest.mark.parametrize('optimize_weight', [False, True])
def test_reconstruction_keeps_suffix_floating_point(
    block_type, reconstruction, optimize_weight, monkeypatch,
):
    upstream, current, downstream = [make_block(block_type) for _ in range(3)]
    model = nn.Sequential(upstream, current, downstream)
    # Reproduce GetLayerInpOut's model-wide activation-quantization enable.
    for module in model.modules():
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            module.set_quant_state(False, True)
    for module in upstream.modules():
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            module.trained = True

    recon = importlib.import_module(f'quant.{reconstruction}_recon')
    monkeypatch.setattr(recon, 'include', False)
    suffix, _ = recon.find_unquantized_module(model, [], [])
    current.set_quant_state(optimize_weight, True)

    assert suffix == [downstream]
    for module in downstream.modules():
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            assert not module.use_act_quant
            assert not module.use_weight_quant
    for module in current.modules():
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            assert module.use_act_quant
            assert module.use_weight_quant == optimize_weight

    x = torch.full((1, 1, 1, 1), 0.4)
    quantized = 1.0 if block_type is QuantBasicBlock else 0.4
    with torch.no_grad():
        torch.testing.assert_close(downstream(x), torch.full_like(x, 0.8))
        torch.testing.assert_close(upstream(x), torch.full_like(x, quantized))
        torch.testing.assert_close(current(x), torch.full_like(x, quantized))


@pytest.mark.parametrize('block_type', BLOCK_TYPES[1:])
def test_block_local_toggle_controls_entry_quantization(block_type):
    block = make_block(block_type)
    x = torch.full((1, 1, 1, 1), 0.4)
    with torch.no_grad():
        for enabled, expected in [(True, 0.4), (False, 0.8), (True, 0.4)]:
            block.set_quant_state(False, enabled)
            torch.testing.assert_close(block(x), torch.full_like(x, expected))
