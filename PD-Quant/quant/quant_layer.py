import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union


class StraightThrough(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return input


def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x


def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred - tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred - tgt).abs().pow(p).mean()


class UniformAffineQuantizer(nn.Module):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.

    :param n_bits: number of bit for quantization
    :param n_levels: number of quantization levels. When provided, it overrides n_bits.
    :param symmetric: if True, the zero_point should always be 0
    :param channel_wise: if True, compute scale and zero_point in each channel
    :param group_count: if set, compute activation scale and zero_point for channel groups in NCHW tensors
    :param scale_method: determines the quantization scale and zero point
    :param prob: for qdrop;
    """

    def __init__(self, n_bits: int = 8, n_levels: Optional[int] = None, symmetric: bool = False,
                 channel_wise: bool = False, scale_method: str = 'minmax',
                 leaf_param: bool = False, prob: float = 1.0, group_count: Optional[int] = None):
        super(UniformAffineQuantizer, self).__init__()
        self.sym = symmetric
        if self.sym:
            raise NotImplementedError
        if group_count is not None and channel_wise:
            raise ValueError('group_count activation quantization is incompatible with channel_wise=True')
        if n_levels is None:
            assert 2 <= n_bits <= 8, 'bitwidth not supported'
            n_levels = 2 ** n_bits
        self.n_bits = None
        self.n_levels = 0
        self._set_quantization_levels(n_levels, preferred_bits=n_bits)
        self.delta = 1.0
        self.zero_point = 0.0
        self.inited = True

        '''if leaf_param, use EMA to set scale'''
        self.leaf_param = leaf_param
        self.channel_wise = channel_wise
        self.group_count = self._normalize_group_count(group_count)
        self.eps = torch.tensor(1e-8, dtype=torch.float32)

        '''mse params'''
        self.scale_method = 'mse'
        self.one_side_dist = None
        self.num = 100

        '''for activation quantization'''
        self.running_min = None
        self.running_max = None

        '''do like dropout'''
        self.prob = prob
        self.is_training = False

    @staticmethod
    def _infer_bits_from_levels(n_levels: int) -> Optional[int]:
        if n_levels < 2:
            return None
        bits = math.log2(n_levels)
        if bits.is_integer():
            return int(bits)
        return None

    def _set_quantization_levels(self, n_levels: int, preferred_bits: Optional[int] = None):
        assert n_levels >= 2, 'number of quantization levels must be at least 2'
        inferred_bits = self._infer_bits_from_levels(n_levels)
        if preferred_bits is not None and 2 ** preferred_bits == n_levels:
            inferred_bits = preferred_bits
        self.n_levels = int(n_levels)
        self.n_bits = inferred_bits

    @staticmethod
    def _normalize_group_count(group_count: Optional[int]) -> Optional[int]:
        if group_count is None:
            return None
        if isinstance(group_count, bool) or int(group_count) != group_count:
            raise ValueError('group_count must be an integer')
        group_count = int(group_count)
        if group_count < 1:
            raise ValueError('group_count must be at least 1')
        if group_count == 1:
            return None
        return group_count

    def set_group_count(self, group_count: Optional[int]):
        if self.channel_wise and group_count is not None:
            raise ValueError('group_count activation quantization is incompatible with channel_wise=True')
        normalized_group_count = self._normalize_group_count(group_count)
        changed = normalized_group_count != self.group_count
        self.group_count = normalized_group_count
        self.one_side_dist = None
        self.running_min = None
        self.running_max = None
        if changed:
            self.set_inited(False)

    def level_count_refactor(self, refactored_levels: int):
        self._set_quantization_levels(refactored_levels)

    def set_inited(self, inited: bool = True):  # inited manually
        self.inited = inited

    def update_quantize_range(self, x_min, x_max):
        if self.running_min is None:
            self.running_min = x_min
            self.running_max = x_max
        self.running_min = 0.1 * x_min + 0.9 * self.running_min
        self.running_max = 0.1 * x_max + 0.9 * self.running_max
        return self.running_min, self.running_max

    def forward(self, x: torch.Tensor):
        if self.inited is False:
            if self.leaf_param:
                self.delta, self.zero_point = self.init_quantization_scale(x.clone().detach(), self.channel_wise)
            else:
                self.delta, self.zero_point = self.init_quantization_scale(x.clone().detach(), self.channel_wise)

        # start quantization
        x_work, original_shape = self._reshape_group_input(x)
        delta, zero_point = self._reshape_qparams_for_input(self.delta, self.zero_point, x_work)
        x_int = round_ste(x_work / delta) + zero_point
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        x_dequant = (x_quant - zero_point) * delta
        if original_shape is not None:
            x_dequant = x_dequant.reshape(original_shape)
        if self.is_training and self.prob < 1.0:
            x_ans = torch.where(torch.rand_like(x) < self.prob, x_dequant, x)
        else:
            x_ans = x_dequant
        return x_ans

    def _reshape_group_input(self, x: torch.Tensor):
        if self.group_count is None:
            return x, None
        if x.dim() != 4:
            raise ValueError('group_count activation quantization expects NCHW input')
        groups = self.group_count
        batch, channels, height, width = x.shape
        if channels % groups != 0:
            raise ValueError('group_count={} does not divide activation channels={}'.format(groups, channels))
        return x.reshape(batch, groups, channels // groups, height, width), x.shape

    def _flatten_group_stats(self, x: torch.Tensor):
        grouped, _ = self._reshape_group_input(x)
        return grouped.permute(1, 0, 2, 3, 4).flatten(1)

    def _reshape_qparams_for_input(self, delta, zero_point, x: torch.Tensor):
        if self.group_count is not None:
            new_shape = [1] * len(x.shape)
            new_shape[1] = self.group_count
            delta = torch.as_tensor(delta, dtype=x.dtype, device=x.device)
            zero_point = torch.as_tensor(zero_point, dtype=x.dtype, device=x.device)
            if delta.numel() == 1:
                delta = delta.expand(self.group_count)
            if zero_point.numel() == 1:
                zero_point = zero_point.expand(self.group_count)
            return delta.reshape(new_shape), zero_point.reshape(new_shape)
        return delta, zero_point

    def lp_loss(self, pred, tgt, p=2.0):
        x = (pred - tgt).abs().pow(p)
        if self.group_count is not None:
            return self._flatten_group_stats(x).mean(1)
        if not self.channel_wise:
            return x.mean()
        else:
            y = torch.flatten(x, 1)
            return y.mean(1)

    def calculate_qparams(self, min_val, max_val):
        # one_dim or one element
        quant_min, quant_max = 0, self.n_levels - 1
        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))

        scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
        scale = torch.max(scale, self.eps)
        zero_point = quant_min - torch.round(min_val_neg / scale)
        zero_point = torch.clamp(zero_point, quant_min, quant_max)
        return scale, zero_point

    def quantize(self, x: torch.Tensor, x_max, x_min):
        x_work, original_shape = self._reshape_group_input(x)
        delta, zero_point = self.calculate_qparams(x_min, x_max)
        if self.group_count is not None:
            new_shape = [1] * len(x_work.shape)
            new_shape[1] = self.group_count
            delta = delta.reshape(new_shape)
            zero_point = zero_point.reshape(new_shape)
        elif self.channel_wise:
            new_shape = [1] * len(x_work.shape)
            new_shape[0] = x_work.shape[0]
            delta = delta.reshape(new_shape)
            zero_point = zero_point.reshape(new_shape)
        x_int = torch.round(x_work / delta)
        x_quant = torch.clamp(x_int + zero_point, 0, self.n_levels - 1)
        x_float_q = (x_quant - zero_point) * delta
        if original_shape is not None:
            x_float_q = x_float_q.reshape(original_shape)
        return x_float_q

    def perform_2D_search(self, x):
        if self.group_count is not None:
            y = self._flatten_group_stats(x)
            x_min, x_max = torch.aminmax(y, dim=1)
            x_max = torch.max(x_max, torch.zeros_like(x_max))
            x_min = torch.min(x_min, torch.zeros_like(x_min))
        elif self.channel_wise:
            y = torch.flatten(x, 1)
            x_min, x_max = torch.aminmax(y, dim=1)
            # may also have the one side distribution in some channels
            x_max = torch.max(x_max, torch.zeros_like(x_max))
            x_min = torch.min(x_min, torch.zeros_like(x_min))
        else:
            x_min, x_max = torch.aminmax(x)
        xrange = x_max - x_min
        best_score = torch.zeros_like(x_min) + (1e+10)
        best_min = x_min.clone()
        best_max = x_max.clone()
        # enumerate xrange
        for i in range(1, self.num + 1):
            tmp_min = torch.zeros_like(x_min)
            tmp_max = xrange / self.num * i
            tmp_delta = (tmp_max - tmp_min) / (self.n_levels - 1)
            # enumerate zp
            for zp in range(0, self.n_levels):
                new_min = tmp_min - zp * tmp_delta
                new_max = tmp_max - zp * tmp_delta
                x_q = self.quantize(x, new_max, new_min)
                score = self.lp_loss(x, x_q, 2.4)
                best_min = torch.where(score < best_score, new_min, best_min)
                best_max = torch.where(score < best_score, new_max, best_max)
                best_score = torch.min(best_score, score)
        return best_min, best_max

    def perform_1D_search(self, x):
        if self.group_count is not None:
            y = self._flatten_group_stats(x)
            x_min, x_max = torch.aminmax(y, dim=1)
        elif self.channel_wise:
            y = torch.flatten(x, 1)
            x_min, x_max = torch.aminmax(y, dim=1)
        else:
            x_min, x_max = torch.aminmax(x)
        xrange = torch.max(x_min.abs(), x_max)
        best_score = torch.zeros_like(x_min) + (1e+10)
        best_min = x_min.clone()
        best_max = x_max.clone()
        # enumerate xrange
        for i in range(1, self.num + 1):
            thres = xrange / self.num * i
            new_min = torch.zeros_like(x_min) if self.one_side_dist == 'pos' else -thres
            new_max = torch.zeros_like(x_max) if self.one_side_dist == 'neg' else thres
            x_q = self.quantize(x, new_max, new_min)
            score = self.lp_loss(x, x_q, 2.4)
            best_min = torch.where(score < best_score, new_min, best_min)
            best_max = torch.where(score < best_score, new_max, best_max)
            best_score = torch.min(score, best_score)
        return best_min, best_max

    def get_x_min_x_max(self, x):
        if self.scale_method != 'mse':
            raise NotImplementedError
        if self.one_side_dist is None:
            self.one_side_dist = 'pos' if x.min() >= 0.0 else 'neg' if x.max() <= 0.0 else 'no'
        if self.one_side_dist != 'no' or self.sym:  # one-side distribution or symmetric value for 1-d search
            best_min, best_max = self.perform_1D_search(x)
        else:  # 2-d search
            best_min, best_max = self.perform_2D_search(x)
        if self.leaf_param:
            return self.update_quantize_range(best_min, best_max)
        return best_min, best_max

    def init_quantization_scale_channel(self, x: torch.Tensor):
        x_min, x_max = self.get_x_min_x_max(x)
        return self.calculate_qparams(x_min, x_max)

    def init_quantization_scale(self, x_clone: torch.Tensor, channel_wise: bool = False):
        if self.group_count is not None:
            delta, zero_point = self.init_quantization_scale_channel(x_clone)
        elif channel_wise:
            # determine the scale and zero point channel-by-channel
            delta, zero_point = self.init_quantization_scale_channel(x_clone)
            new_shape = [1] * len(x_clone.shape)
            new_shape[0] = x_clone.shape[0]
            delta = delta.reshape(new_shape)
            zero_point = zero_point.reshape(new_shape)
        else:
            delta, zero_point = self.init_quantization_scale_channel(x_clone)
        return delta, zero_point

    def bitwidth_refactor(self, refactored_bit: int):
        assert 2 <= refactored_bit <= 8, 'bitwidth not supported'
        self._set_quantization_levels(2 ** refactored_bit, preferred_bits=refactored_bit)

    def precision_repr(self):
        if self.n_bits is None:
            return '{}-level'.format(self.n_levels)
        return '{}-bit/{}-level'.format(self.n_bits, self.n_levels)

    @torch.jit.export
    def extra_repr(self):
        return 'precision={}, is_training={}, inited={}'.format(
            self.precision_repr(), self.is_training, self.inited
        )


class QuantModule(nn.Module):
    """
    Quantized Module that can perform quantized convolution or normal convolution.
    To activate quantization, please use set_quant_state function.
    """

    def __init__(self, org_module: Union[nn.Conv2d, nn.Linear], weight_quant_params: dict = {},
                 act_quant_params: dict = {}, disable_act_quant=False):
        super(QuantModule, self).__init__()
        if isinstance(org_module, nn.Conv2d):
            self.fwd_kwargs = dict(stride=org_module.stride, padding=org_module.padding,
                                   dilation=org_module.dilation, groups=org_module.groups)
            self.fwd_func = F.conv2d
        else:
            self.fwd_kwargs = dict()
            self.fwd_func = F.linear
        self.weight = org_module.weight
        self.org_weight = org_module.weight.data.clone()
        if org_module.bias is not None:
            self.bias = org_module.bias
            self.org_bias = org_module.bias.data.clone()
        else:
            self.bias = None
            self.org_bias = None
        # de-activate the quantized forward default
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize quantizer
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params)
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

        self.norm_function = StraightThrough()
        self.activation_function = StraightThrough()
        self.ignore_reconstruction = False
        self.disable_act_quant = disable_act_quant
        self.trained = False

    def forward(self, input: torch.Tensor):
        if self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.org_weight
            bias = self.org_bias
        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
        # disable act quantization is designed for convolution before elemental-wise operation,
        # in that case, we apply activation function and quantization after ele-wise op.
        out = self.norm_function(out)
        out = self.activation_function(out)
        if self.disable_act_quant:
            return out
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    @torch.jit.export
    def extra_repr(self):
        return 'w={}, a={}, disable_act_quant={}'.format(
            self.weight_quantizer.precision_repr(), self.act_quantizer.precision_repr(), self.disable_act_quant
        )
