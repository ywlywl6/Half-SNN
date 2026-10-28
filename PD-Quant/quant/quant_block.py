import torch
import torch.nn as nn
from .quant_layer import QuantModule, StraightThrough, UniformAffineQuantizer
from models.resnet import BasicBlock, Bottleneck
from models.regnet import ResBottleneckBlock
from models.mobilenetv2 import InvertedResidual
from models.mnasnet import _InvertedResidual


class BaseQuantBlock(nn.Module):
    """
    Base implementation of block structures for all networks.
    Due to the branch architecture, we have to perform activation function
    and quantization after the elemental-wise add operation, therefore, we
    put this part in this class.
    """
    def __init__(self):
        super().__init__()
        self.use_weight_quant = False
        self.use_act_quant = False
        self.ignore_reconstruction = False
        self.trained = False

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for m in self.modules():
            # MS entry activations are nested BaseQuantBlocks with their own state.
            if m is not self and isinstance(m, (QuantModule, BaseQuantBlock)):
                m.set_quant_state(weight_quant, act_quant)


class QuantBasicBlock(BaseQuantBlock):
    """
    Implementation of Quantized BasicBlock used in ResNet-18 and ResNet-34.
    """
    def __init__(self, basic_block: BasicBlock, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.conv1 = QuantModule(basic_block.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = basic_block.bn1
        self.conv1.activation_function = basic_block.relu1
        self.conv2 = QuantModule(basic_block.conv2, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv2.norm_function = basic_block.bn2

        if basic_block.downsample is None:
            self.downsample = None
        else:
            self.downsample = QuantModule(basic_block.downsample[0], weight_quant_params, act_quant_params,
                                          disable_act_quant=True)
            self.downsample.norm_function = basic_block.downsample[1]
        self.activation_function = basic_block.relu2
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        out = self.activation_function(out)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class QuantCifarBasicBlock(BaseQuantBlock):
    """
    Quantized BasicBlock used in CIFAR ResNet implementations with shortcut.
    """
    def __init__(self, basic_block: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.identity_shortcut_mode = 'default'
        self.identity_shortcut_scale = None
        self.identity_input_scale = None
        self.identity_input_levels = None
        self.conv1 = QuantModule(basic_block.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = basic_block.bn1
        self.conv1.activation_function = getattr(basic_block, 'relu1', nn.ReLU(inplace=True))
        self.conv2 = QuantModule(basic_block.conv2, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv2.norm_function = basic_block.bn2
        self.shortcut = self._build_shortcut(basic_block.shortcut, weight_quant_params, act_quant_params)
        self.activation_function = getattr(basic_block, 'relu2', nn.ReLU(inplace=True))
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    @staticmethod
    def _build_shortcut(shortcut: nn.Module, weight_quant_params: dict, act_quant_params: dict):
        if isinstance(shortcut, nn.Sequential):
            if len(shortcut) == 0:
                return None
            if isinstance(shortcut[0], nn.Conv2d):
                shortcut_module = QuantModule(shortcut[0], weight_quant_params, act_quant_params,
                                              disable_act_quant=True)
                shortcut_module.norm_function = shortcut[1] if len(shortcut) > 1 else StraightThrough()
                return shortcut_module
        return shortcut

    def _identity_shortcut_residual(self, x):
        if self.identity_shortcut_mode == 'default':
            return x
        if self.identity_input_scale is None:
            raise ValueError('identity_input_scale must be set for non-default identity shortcut mode')
        levels = self.identity_input_levels
        if levels is None:
            levels = self.act_quantizer.n_levels
        code = torch.round(x / float(self.identity_input_scale))
        code = torch.clamp(code, 0, int(levels) - 1).to(dtype=x.dtype)
        output_scale = torch.as_tensor(self.act_quantizer.delta, dtype=x.dtype, device=x.device)
        if output_scale.numel() != 1:
            raise ValueError('Only scalar output activation scales are supported for identity shortcut routing')
        if self.identity_shortcut_mode == 'identity1':
            return code * output_scale
        if self.identity_shortcut_mode == 'sdrn':
            if self.identity_shortcut_scale is None:
                raise ValueError('identity_shortcut_scale must be set for sdrn shortcut mode')
            return code * output_scale * float(self.identity_shortcut_scale)
        raise ValueError('Unsupported identity_shortcut_mode: {}'.format(self.identity_shortcut_mode))

    def forward(self, x):
        if self.shortcut is None:
            residual = self._identity_shortcut_residual(x)
        else:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        out = self.activation_function(out)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class QuantCifarPreActBasicBlock(BaseQuantBlock):
    """
    Quantized pre-activation BasicBlock used in CIFAR ResNetMS implementations.
    """
    def __init__(self, basic_block: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.pre_activation1 = QuantActivation(getattr(basic_block, 'relu1', StraightThrough()), act_quant_params)
        self.conv1 = QuantModule(basic_block.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = basic_block.bn1
        self.conv1.activation_function = getattr(basic_block, 'relu2', StraightThrough())
        self.conv2 = QuantModule(basic_block.conv2, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv2.norm_function = basic_block.bn2
        self.shortcut = QuantCifarBasicBlock._build_shortcut(
            basic_block.shortcut, weight_quant_params, act_quant_params
        )

    def forward(self, x):
        residual = x if self.shortcut is None else self.shortcut(x)
        act_input = x.clone() if getattr(self.pre_activation1.activation_function, 'inplace', False) else x
        out = self.pre_activation1(act_input)
        out = self.conv1(out)
        out = self.conv2(out)
        out += residual
        return out


def _module_or_identity(module: nn.Module):
    if module is None:
        return StraightThrough()
    return module


def _compose_modules(*modules: nn.Module):
    return nn.Sequential(*[_module_or_identity(module) for module in modules])


def _build_residual_projection(projection: nn.Module, weight_quant_params: dict, act_quant_params: dict):
    if projection is None:
        return None
    if isinstance(projection, nn.Sequential):
        if len(projection) == 0:
            return None
        if isinstance(projection[0], nn.Conv2d):
            projection_module = QuantModule(
                projection[0],
                weight_quant_params,
                act_quant_params,
                disable_act_quant=True,
            )
            projection_module.norm_function = _compose_modules(*projection[1:])
            return projection_module
    return projection


class QuantMSPreActBasicBlock(BaseQuantBlock):
    """
    Quantized pre-activation BasicBlock used in ImageNet MS-ResNet variants.
    """

    def __init__(self, basic_block: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.pre_activation1 = QuantActivation(getattr(basic_block, 'act1', StraightThrough()), act_quant_params)
        self.conv1 = QuantModule(basic_block.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = _compose_modules(
            getattr(basic_block, 'bn1', None),
            getattr(basic_block, 'drop_block', None),
            getattr(basic_block, 'aa', None),
        )
        self.conv1.activation_function = getattr(basic_block, 'act2', StraightThrough())
        self.conv2 = QuantModule(basic_block.conv2, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv2.norm_function = _compose_modules(
            getattr(basic_block, 'bn2', None),
            getattr(basic_block, 'se', None),
            getattr(basic_block, 'drop_path', None),
        )
        self.downsample = _build_residual_projection(basic_block.downsample, weight_quant_params, act_quant_params)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        act_input = x.clone() if getattr(self.pre_activation1.activation_function, 'inplace', False) else x
        out = self.pre_activation1(act_input)
        out = self.conv1(out)
        out = self.conv2(out)
        out += residual
        return out


class QuantMSPreActBottleneck(BaseQuantBlock):
    """
    Quantized pre-activation Bottleneck used in ImageNet MS-ResNet variants.
    """

    def __init__(self, bottleneck: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.pre_activation1 = QuantActivation(getattr(bottleneck, 'act1', StraightThrough()), act_quant_params)
        self.conv1 = QuantModule(bottleneck.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = getattr(bottleneck, 'bn1', StraightThrough())
        self.conv1.activation_function = getattr(bottleneck, 'act2', StraightThrough())
        self.conv2 = QuantModule(bottleneck.conv2, weight_quant_params, act_quant_params)
        self.conv2.norm_function = _compose_modules(
            getattr(bottleneck, 'bn2', None),
            getattr(bottleneck, 'drop_block', None),
            getattr(bottleneck, 'aa', None),
        )
        self.conv2.activation_function = getattr(bottleneck, 'act3', StraightThrough())
        self.conv3 = QuantModule(bottleneck.conv3, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv3.norm_function = _compose_modules(
            getattr(bottleneck, 'bn3', None),
            getattr(bottleneck, 'se', None),
            getattr(bottleneck, 'drop_path', None),
        )
        self.downsample = _build_residual_projection(bottleneck.downsample, weight_quant_params, act_quant_params)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        act_input = x.clone() if getattr(self.pre_activation1.activation_function, 'inplace', False) else x
        out = self.pre_activation1(act_input)
        out = self.conv1(out)
        out = self.conv2(out)
        out = self.conv3(out)
        out += residual
        return out


class QuantActivation(BaseQuantBlock):
    """
    Standalone activation quantizer for activations that are not attached to a preceding QuantModule.
    """
    def __init__(self, activation_function: nn.Module, act_quant_params: dict = {}):
        super().__init__()
        self.activation_function = activation_function
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        out = self.activation_function(x)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class QuantBottleneck(BaseQuantBlock):
    """
    Implementation of Quantized Bottleneck Block used in ResNet-50, -101 and -152.
    """

    def __init__(self, bottleneck: Bottleneck, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.conv1 = QuantModule(bottleneck.conv1, weight_quant_params, act_quant_params)
        self.conv1.norm_function = bottleneck.bn1
        self.conv1.activation_function = bottleneck.relu1
        self.conv2 = QuantModule(bottleneck.conv2, weight_quant_params, act_quant_params)
        self.conv2.norm_function = bottleneck.bn2
        self.conv2.activation_function = bottleneck.relu2
        self.conv3 = QuantModule(bottleneck.conv3, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv3.norm_function = bottleneck.bn3

        if bottleneck.downsample is None:
            self.downsample = None
        else:
            self.downsample = QuantModule(bottleneck.downsample[0], weight_quant_params, act_quant_params,
                                          disable_act_quant=True)
            self.downsample.norm_function = bottleneck.downsample[1]
        # modify the activation function to ReLU
        self.activation_function = bottleneck.relu3
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out += residual
        out = self.activation_function(out)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class QuantResBottleneckBlock(BaseQuantBlock):
    """
    Implementation of Quantized Bottleneck Blockused in RegNetX (no SE module).
    """

    def __init__(self, bottleneck: ResBottleneckBlock, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()
        self.conv1 = QuantModule(bottleneck.f.a, weight_quant_params, act_quant_params)
        self.conv1.norm_function = bottleneck.f.a_bn
        self.conv1.activation_function = bottleneck.f.a_relu
        self.conv2 = QuantModule(bottleneck.f.b, weight_quant_params, act_quant_params)
        self.conv2.norm_function = bottleneck.f.b_bn
        self.conv2.activation_function = bottleneck.f.b_relu
        self.conv3 = QuantModule(bottleneck.f.c, weight_quant_params, act_quant_params, disable_act_quant=True)
        self.conv3.norm_function = bottleneck.f.c_bn

        if bottleneck.proj_block:
            self.downsample = QuantModule(bottleneck.proj, weight_quant_params, act_quant_params,
                                          disable_act_quant=True)
            self.downsample.norm_function = bottleneck.bn
        else:
            self.downsample = None
        # copying all attributes in original block
        self.proj_block = bottleneck.proj_block

        self.activation_function = bottleneck.relu
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        residual = x if not self.proj_block else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out += residual
        out = self.activation_function(out)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class QuantInvertedResidual(BaseQuantBlock):
    """
    Implementation of Quantized Inverted Residual Block used in MobileNetV2.
    Inverted Residual does not have activation function.
    """

    def __init__(self, inv_res: InvertedResidual, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()

        self.use_res_connect = inv_res.use_res_connect
        self.expand_ratio = inv_res.expand_ratio
        if self.expand_ratio == 1:
            self.conv = nn.Sequential(
                QuantModule(inv_res.conv[0], weight_quant_params, act_quant_params),
                QuantModule(inv_res.conv[3], weight_quant_params, act_quant_params, disable_act_quant=True),
            )
            self.conv[0].norm_function = inv_res.conv[1]
            self.conv[0].activation_function = nn.ReLU6()
            self.conv[1].norm_function = inv_res.conv[4]
        else:
            self.conv = nn.Sequential(
                QuantModule(inv_res.conv[0], weight_quant_params, act_quant_params),
                QuantModule(inv_res.conv[3], weight_quant_params, act_quant_params),
                QuantModule(inv_res.conv[6], weight_quant_params, act_quant_params, disable_act_quant=True),
            )
            self.conv[0].norm_function = inv_res.conv[1]
            self.conv[0].activation_function = nn.ReLU6()
            self.conv[1].norm_function = inv_res.conv[4]
            self.conv[1].activation_function = nn.ReLU6()
            self.conv[2].norm_function = inv_res.conv[7]
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        if self.use_res_connect:
            out = x + self.conv(x)
        else:
            out = self.conv(x)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


class _QuantInvertedResidual(BaseQuantBlock):
    def __init__(self, _inv_res: _InvertedResidual, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        super().__init__()

        self.apply_residual = _inv_res.apply_residual
        self.conv = nn.Sequential(
            QuantModule(_inv_res.layers[0], weight_quant_params, act_quant_params),
            QuantModule(_inv_res.layers[3], weight_quant_params, act_quant_params),
            QuantModule(_inv_res.layers[6], weight_quant_params, act_quant_params, disable_act_quant=True),
        )
        self.conv[0].activation_function = nn.ReLU()
        self.conv[0].norm_function = _inv_res.layers[1]
        self.conv[1].activation_function = nn.ReLU()
        self.conv[1].norm_function = _inv_res.layers[4]
        self.conv[2].norm_function = _inv_res.layers[7]
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

    def forward(self, x):
        if self.apply_residual:
            out = x + self.conv(x)
        else:
            out = self.conv(x)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out


specials = {
    BasicBlock: QuantBasicBlock,
    Bottleneck: QuantBottleneck,
    ResBottleneckBlock: QuantResBottleneckBlock,
    InvertedResidual: QuantInvertedResidual,
    _InvertedResidual: _QuantInvertedResidual,
}

specials_unquantized = [nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.Dropout, nn.ReLU, nn.ReLU6]


def is_cifar_basic_block(module: nn.Module) -> bool:
    return (
        hasattr(module, 'conv1')
        and hasattr(module, 'bn1')
        and hasattr(module, 'conv2')
        and hasattr(module, 'bn2')
        and hasattr(module, 'shortcut')
        and not hasattr(module, 'downsample')
    )


def is_cifar_preact_basic_block(module: nn.Module) -> bool:
    child_names = [name for name, _ in module.named_children()]
    return is_cifar_basic_block(module) and len(child_names) > 0 and child_names[0] == 'relu1'


def is_imagenet_ms_basic_block(module: nn.Module) -> bool:
    return (
        hasattr(module, 'act1')
        and hasattr(module, 'conv1')
        and hasattr(module, 'bn1')
        and hasattr(module, 'act2')
        and hasattr(module, 'conv2')
        and hasattr(module, 'bn2')
        and hasattr(module, 'downsample')
        and not hasattr(module, 'shortcut')
        and not hasattr(module, 'conv3')
    )


def is_imagenet_ms_bottleneck(module: nn.Module) -> bool:
    return (
        hasattr(module, 'act1')
        and hasattr(module, 'conv1')
        and hasattr(module, 'bn1')
        and hasattr(module, 'act2')
        and hasattr(module, 'conv2')
        and hasattr(module, 'bn2')
        and hasattr(module, 'act3')
        and hasattr(module, 'conv3')
        and hasattr(module, 'bn3')
        and hasattr(module, 'downsample')
        and not hasattr(module, 'shortcut')
    )


def build_special_block(module: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
    if type(module) in specials:
        return specials[type(module)](module, weight_quant_params, act_quant_params)
    if is_imagenet_ms_bottleneck(module):
        return QuantMSPreActBottleneck(module, weight_quant_params, act_quant_params)
    if is_imagenet_ms_basic_block(module):
        return QuantMSPreActBasicBlock(module, weight_quant_params, act_quant_params)
    if is_cifar_preact_basic_block(module):
        return QuantCifarPreActBasicBlock(module, weight_quant_params, act_quant_params)
    if is_cifar_basic_block(module):
        return QuantCifarBasicBlock(module, weight_quant_params, act_quant_params)
    return None
