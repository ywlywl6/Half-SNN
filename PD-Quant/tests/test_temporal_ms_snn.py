import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import hubconf
from quant import QuantModel, QuantModule
from quant.adaptive_rounding import AdaRoundQuantizer
from quant.quant_layer import UniformAffineQuantizer
from snn.act_meta import collect_act_meta
from snn.imagenet_resnet_fast_snn import build_imagenet_resnet_fast_snn, normalize_conversion_mode
from snn.imagenet_resnet_temporal_snn import FrozenQuantAffine, TemporalMSBlock


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_qann(arch, levels=5):
    torch.manual_seed(17)
    base = getattr(hubconf, arch)(pretrained=False)
    # Exercise residual paths and folded biases, including zero-init BN layers.
    with torch.no_grad():
        for layer in base.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.weight.fill_(1.0)
                layer.bias.uniform_(-0.1, 0.1)
    qann = QuantModel(base, {"n_bits": 4}, {"n_levels": levels, "leaf_param": True})
    qann.disable_network_output_quantization()
    index = 0
    for layer in qann.modules():
        if isinstance(layer, UniformAffineQuantizer) and layer.leaf_param:
            layer.delta = nn.Parameter(torch.tensor(0.0625 * 2 ** (index % 3)))
            layer.zero_point = torch.tensor(0.0)
            layer.set_inited(True)
            index += 1
    qann.set_quant_state(weight_quant=False, act_quant=True)
    qann.eval()
    meta = collect_act_meta(qann, arch, "imagenet", "test", False)
    return qann, meta


@pytest.fixture(scope="module", params=["resnet18ms", "resnet34ms", "resnet50ms", "regnetxms_032"])
def source(request):
    return make_qann(request.param)


def affine(module, x, steps=1):
    """Read the source QANN directly, without using converted SNN modules."""
    if isinstance(module, QuantModule):
        weight = module.weight_quantizer(module.weight) if module.use_weight_quant else module.org_weight
        bias = module.bias if module.use_weight_quant else module.org_bias
        kwargs = module.fwd_kwargs
    else:
        weight, bias = module.weight, module.bias
        kwargs = dict(stride=module.stride, padding=module.padding,
                      dilation=module.dilation, groups=module.groups) if weight.dim() == 4 else {}
    bias = None if bias is None else bias / steps
    if weight.dim() == 4:
        return F.conv2d(x, weight, bias, **kwargs)
    return F.linear(x, weight, bias)


def shortcut(module, x, steps):
    if module is None:
        return x
    if isinstance(module, (QuantModule, nn.Conv2d)):
        return affine(module, x, steps)
    children = list(module.children())
    if children:
        for child in children:
            x = shortcut(child, x, steps)
        return x
    return module(x)


def step_reference(qann, meta, images, signed):
    """Run a whole network at time t before advancing to time t+1.

The reference uses physical thresholds delta, unlike the implementation's
normalized unit-threshold neurons, and reads weights from the source QANN.
"""
    model = qann.model
    scales = {point["name"]: float(point["delta"]) for point in meta["points"]}
    states = {}
    steps = images.shape[1]
    is_regnet = hasattr(model, "s1")
    stage_names = ("s1", "s2", "s3", "s4") if is_regnet else ("layer1", "layer2", "layer3", "layer4")

    def fire(x, name):
        delta = scales[name]
        membrane, count = states.get(name, (torch.full_like(x, delta / 2), torch.zeros_like(x)))
        membrane = membrane + x
        positive = (membrane >= delta).to(x.dtype)
        membrane = membrane - positive * delta
        negative = ((membrane <= -1e-3 * delta) & (count > 0)).to(x.dtype) if signed else torch.zeros_like(x)
        states[name] = membrane + negative * delta, count + positive - negative
        return (positive - negative) * delta

    outputs = []
    for time in range(steps):
        if is_regnet:
            out = affine(model.stem.conv, images[:, time]) / steps
        else:
            out = model.maxpool(affine(model.conv1, images[:, time])) / steps
        for stage_name in stage_names:
            for name, block in getattr(model, stage_name).named_children():
                prefix = "model.{}.{}".format(stage_name, name)
                identity = shortcut(block.downsample, out, steps)
                out = fire(out, prefix + ".pre_activation1")
                out = fire(affine(block.conv1, out, steps), prefix + ".conv1")
                out = affine(block.conv2, out, steps)
                if hasattr(block, "conv3"):
                    out = fire(out, prefix + ".conv2")
                    out = affine(block.conv3, out, steps)
                out = out + identity
        if is_regnet:
            out = fire(out, "model.final_conv")
            out = model.head.drop(model.head.global_pool(out).flatten(1))
            out = affine(model.head.fc, out, steps)
        else:
            out = fire(out, "model.final_act")
            out = affine(model.fc, model.global_pool(out).flatten(1), steps)
        outputs.append(out)
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("signed", [False, True])
def test_sequence_matches_independent_step_reference(source, signed):
    qann, meta = source
    torch.manual_seed(23)
    images = torch.randn(1, 4, 3, 32, 32)
    # The public builder's default must preserve the same time axis as the
    # independent reference; callers need not opt into temporal conversion.
    net = build_imagenet_resnet_fast_snn(qann, meta, signed=signed).eval()
    shapes = []
    handles = [layer.register_forward_hook(lambda _, inputs, output: shapes.append(tuple(output.shape)))
               for layer in net.modules() if isinstance(layer, TemporalMSBlock)]
    with torch.no_grad():
        expected = step_reference(qann, meta, images, signed)
        actual = net.forward_sequence(images)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(net(images), actual.sum(dim=1), rtol=0, atol=0)
        torch.testing.assert_close(net.forward_sequence(images), actual, rtol=0, atol=0)
    for handle in handles:
        handle.remove()
    assert shapes and all(len(shape) == 5 and shape[:2] == (1, 4) for shape in shapes)


def test_future_inputs_cannot_change_past_outputs(source):
    qann, meta = source
    torch.manual_seed(29)
    images = torch.randn(1, 4, 3, 32, 32)
    future_changed = images.clone()
    future_changed[:, 2:] = torch.randn_like(images[:, 2:]) * 3
    net = build_imagenet_resnet_fast_snn(qann, meta, conversion_mode="temporal").eval()
    with torch.no_grad():
        before = net.forward_sequence(images)
        after = net.forward_sequence(future_changed)
    torch.testing.assert_close(before[:, :2], after[:, :2], rtol=0, atol=0)
    assert not torch.equal(before[:, 2:], after[:, 2:])


def test_static_stem_matches_explicit_input_repeat(source):
    qann, meta = source
    net = build_imagenet_resnet_fast_snn(qann, meta, conversion_mode="temporal", stem_mode="input_repeat").eval()
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        static = net(images)
        repeated = net(images.unsqueeze(1).repeat(1, 4, 1, 1, 1))
        separately = torch.cat([net(image.unsqueeze(0)) for image in images])
    torch.testing.assert_close(static, repeated, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(static, separately, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("signed", [False, True])
def test_one_step_matches_two_level_qann(signed):
    qann, meta = make_qann("resnet18ms", levels=2)
    net = build_imagenet_resnet_fast_snn(qann, meta, conversion_mode="temporal", signed=signed).eval()
    with torch.no_grad():
        images = torch.randn(2, 3, 32, 32)
        torch.testing.assert_close(net(images), qann(images), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("adaround", [False, True])
def test_conversion_preserves_effective_quantized_weights(adaround):
    layer = QuantModule(nn.Conv2d(4, 4, 1, groups=2), {"n_bits": 2}, {})
    quantizer = layer.weight_quantizer
    quantizer.delta = torch.tensor(0.25)
    quantizer.zero_point = torch.tensor(2.0)
    quantizer.set_inited(True)
    if adaround:
        layer.weight_quantizer = AdaRoundQuantizer(quantizer, layer.weight.detach(), "learned_hard_sigmoid")
        layer.weight_quantizer.soft_targets = False
    layer.set_quant_state(weight_quant=True, act_quant=False)
    saved_weight = layer.weight.detach().clone()
    with torch.no_grad():
        frozen = FrozenQuantAffine(layer, bias_divisor=4)
        images = torch.randn(2, 4, 5, 5)
        expected = affine(layer, images, steps=4)
        torch.testing.assert_close(frozen(images), expected, rtol=0, atol=0)
    assert not torch.equal(frozen.weight, layer.org_weight)
    torch.testing.assert_close(layer.weight, saved_weight, rtol=0, atol=0)


def test_incompatible_activation_metadata_is_rejected(source):
    qann, meta = source
    invalid = copy.deepcopy(meta)
    invalid["points"][0]["zero_point"] = 1
    with pytest.raises(ValueError, match="zero-points"):
        build_imagenet_resnet_fast_snn(qann, invalid, conversion_mode="temporal")
    with pytest.raises(ValueError, match="T = n_levels"):
        build_imagenet_resnet_fast_snn(qann, meta, default_n_levels=3, conversion_mode="temporal")


def test_cli_and_api_defaults_select_signed_temporal():
    from main_imagenet_fast_snn import build_arg_parser

    args = build_arg_parser().parse_args(["--recon_checkpoint_path", "example.pt"])
    assert args.conversion_mode == normalize_conversion_mode(None) == normalize_conversion_mode("") == "temporal"
    assert not args.unsigned


@pytest.mark.parametrize("mode", ["scaled", "threshold"])
def test_earlier_modes_remain_explicitly_selectable(mode):
    from main_imagenet_fast_snn import build_arg_parser

    args = build_arg_parser().parse_args(["--recon_checkpoint_path", "example.pt", "--conversion_mode", mode])
    qann, meta = make_qann("resnet18ms")
    net = build_imagenet_resnet_fast_snn(qann, meta, conversion_mode=args.conversion_mode).eval()
    assert not hasattr(net, "forward_sequence")
    with torch.no_grad():
        logits = net(torch.randn(1, 3, 32, 32))
    assert logits.shape == (1, 1000)
    assert torch.isfinite(logits).all()
