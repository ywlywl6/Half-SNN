import math

import torch as t
import torch.distributed as dist

from .quantizer import Quantizer


def round_pass(x):
    y = x.round()
    return (y - x).detach() + x


class TrsQuan(Quantizer):
    """TRS-style uniform quantizer.

    This follows the quantizer described in the TRS paper instead of the
    original LSQ formulation:
    1. Inputs are scaled and discretized to fixed-point levels.
    2. Outputs are not post-scaled by the learned step size.
    3. Weight scales can be frozen so transition points stay fixed.
    """

    def __init__(
        self,
        bit=None,
        all_positive=False,
        symmetric=False,
        per_channel=False,
        trainable=True,
        level=None,
        group_count=None,
    ):
        super().__init__(bit)
        if per_channel:
            raise ValueError("TRS quantizer currently supports per_channel=False only.")
        if group_count is not None:
            if isinstance(group_count, bool) or int(group_count) != group_count:
                raise ValueError("TRS group_count must be an integer.")
            group_count = int(group_count)
            if group_count < 1:
                raise ValueError("TRS group_count must be at least 1.")
            if group_count == 1:
                group_count = None
        if level is not None:
            if isinstance(level, bool) or int(level) != level:
                raise ValueError("TRS activation level must be an integer.")
            level = int(level)
            if level < 2:
                raise ValueError("TRS activation level must be at least 2.")

        self.bit = bit
        self.level = level
        self.all_positive = all_positive
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.trainable = trainable
        self.group_count = group_count
        self.is_trs_quantizer = True
        self.init_only_on_training = False

        if all_positive:
            if symmetric:
                raise ValueError("Positive quantization cannot be symmetric.")
            self.thd_neg = 0
            if level is None:
                if bit is None:
                    raise ValueError("TRS quantizer requires bit or level.")
                self.thd_pos = 2 ** bit - 1
                self.gamma = 2 ** bit
            else:
                self.thd_pos = level - 1
                self.gamma = level
        else:
            if level is not None:
                raise ValueError("TRS activation level currently supports all_positive=True only.")
            if bit is None:
                raise ValueError("TRS signed quantization requires bit.")
            self.thd_neg = -2 ** (bit - 1) + (1 if symmetric else 0)
            self.thd_pos = 2 ** (bit - 1) - 1
            self.gamma = 2 ** (bit - 1)

        scale_shape = (group_count,) if group_count is not None else (1,)
        if trainable:
            self.s = t.nn.Parameter(t.ones(scale_shape))
        else:
            self.register_buffer("s", t.ones(scale_shape))
        self.register_buffer("initialized", t.tensor(False))

    def _fill_scale(self, value):
        if not t.is_tensor(value):
            value = t.tensor(float(value), device=self.s.device, dtype=self.s.dtype)
        value = value.to(device=self.s.device, dtype=self.s.dtype)
        if value.numel() == 1 and self.s.numel() > 1:
            value = value.expand_as(self.s)
        if value.numel() != self.s.numel():
            raise ValueError(
                "TRS quantizer expects %d scale value(s), got %d."
                % (self.s.numel(), value.numel())
            )
        self.s.data.copy_(value.reshape_as(self.s))
        self.initialized.fill_(True)

    def _sync_initialized_state(self):
        if not self.training or not (dist.is_available() and dist.is_initialized()):
            return
        dist.broadcast(self.s.data, src=0)
        initialized = self.initialized.to(dtype=t.uint8)
        dist.broadcast(initialized, src=0)
        self.initialized.copy_(initialized.to(dtype=t.bool))

    def init_from(self, x, *args, **kwargs):
        x_detached = x.detach().float()
        if self.group_count is not None:
            if x_detached.dim() != 4:
                raise ValueError("TRS group-wise activation quantizer expects NCHW input.")
            groups = self.group_count
            channels = x_detached.shape[1]
            if channels % groups != 0:
                raise ValueError(
                    "TRS group_count=%d does not divide activation channels=%d."
                    % (groups, channels)
                )
            x_detached = x_detached.reshape(
                x_detached.shape[0],
                groups,
                channels // groups,
                x_detached.shape[2],
                x_detached.shape[3],
            )
            reduce_dims = (0, 2, 3, 4)
        else:
            reduce_dims = None

        if self.all_positive:
            # Match the initialization used in the released TRS code.
            init = x_detached.std(dim=reduce_dims) / math.sqrt(1 - 2 / math.pi) * 3.0
        else:
            init = x_detached.std(dim=reduce_dims) * 3.0
        init = t.where(t.isfinite(init) & (init > 0), init, t.ones_like(init))
        self._fill_scale(init)

    def _scale(self):
        return self.s.abs() + 1e-6

    def _reshape_for_group_quantization(self, x, scale):
        if self.group_count is None:
            return x, scale.float(), None

        if x.dim() != 4:
            raise ValueError("TRS group-wise activation quantizer expects NCHW input.")
        groups = self.group_count
        batch, channels, height, width = x.shape
        if channels % groups != 0:
            raise ValueError(
                "TRS group_count=%d does not divide activation channels=%d."
                % (groups, channels)
            )
        grouped = x.reshape(batch, groups, channels // groups, height, width)
        grouped_scale = scale.float().reshape(1, groups, 1, 1, 1)
        return grouped, grouped_scale, x.shape

    def quantize_with_indices(self, x):
        input_dtype = x.dtype
        input_is_float = x.is_floating_point()
        if input_is_float:
            x = x.float()

        needs_init = not bool(self.initialized) and (
            not self.init_only_on_training or self.training
        )
        if needs_init:
            self.init_from(x)
            self._sync_initialized_state()

        scale = self._scale()
        x_grouped, scale, original_shape = self._reshape_for_group_quantization(x, scale)
        normalized = x_grouped / scale
        normalized = normalized * self.gamma
        normalized = normalized.clamp(self.thd_neg, self.thd_pos)
        discrete = round_pass(normalized)
        quantized = discrete / self.gamma
        if original_shape is not None:
            discrete = discrete.reshape(original_shape)
            quantized = quantized.reshape(original_shape)
        if input_is_float and quantized.dtype != input_dtype:
            quantized = quantized.to(dtype=input_dtype)
        return quantized, discrete

    def forward(self, x):
        quantized, _ = self.quantize_with_indices(x)
        return quantized
