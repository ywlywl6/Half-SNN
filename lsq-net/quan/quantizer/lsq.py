import math

import torch as t
import torch.distributed as dist

from .quantizer import Quantizer


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x):
    y = x.round()
    y_grad = x
    return (y - y_grad).detach() + y_grad


class LsqQuan(Quantizer):
    def __init__(
        self,
        bit=None,
        all_positive=False,
        symmetric=False,
        per_channel=True,
        level=None,
        init_mode='legacy',
        init_on_forward=False,
        init_only_on_training=True,
    ):
        super().__init__(bit)

        if level is not None:
            if isinstance(level, bool) or int(level) != level:
                raise ValueError("LSQ activation level must be an integer.")
            level = int(level)
            if level < 2:
                raise ValueError("LSQ activation level must be at least 2.")

        if all_positive:
            assert not symmetric, "Positive quantization cannot be symmetric"
            # unsigned activation is quantized to [0, level-1] when level is set
            self.thd_neg = 0
            if level is None:
                if bit is None:
                    raise ValueError("LSQ quantizer requires bit or level.")
                self.thd_pos = 2 ** bit - 1
                self.gamma = 2 ** bit
            else:
                self.thd_pos = level - 1
                self.gamma = level
        else:
            if level is not None:
                raise ValueError("LSQ activation level currently supports all_positive=True only.")
            if bit is None:
                raise ValueError("LSQ signed quantization requires bit.")
            if symmetric:
                # signed weight/activation is quantized to [-2^(b-1)+1, 2^(b-1)-1]
                self.thd_neg = - 2 ** (bit - 1) + 1
                self.thd_pos = 2 ** (bit - 1) - 1
            else:
                # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
                self.thd_neg = - 2 ** (bit - 1)
                self.thd_pos = 2 ** (bit - 1) - 1
            self.gamma = 2 ** (bit - 1)

        if init_mode not in {'legacy', 'trs'}:
            raise ValueError("LSQ init_mode must be one of {'legacy', 'trs'}.")
        self.bit = bit
        self.level = level
        self.all_positive = all_positive
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.init_mode = init_mode
        self.init_on_forward = bool(init_on_forward)
        self.init_only_on_training = bool(init_only_on_training)
        self.s = t.nn.Parameter(t.ones(1))
        self.register_buffer("initialized", t.tensor(False))

    def init_from(self, x, *args, **kwargs):
        x_detached = x.detach().float()
        if self.init_mode == 'trs':
            self._init_from_trs_scale(x_detached)
        else:
            self._init_from_legacy_lsq(x_detached)
        self.initialized.fill_(True)

    def _set_scale(self, value):
        value = value.to(device=self.s.device, dtype=self.s.dtype)
        if value.shape == self.s.shape:
            self.s.data.copy_(value)
            return
        if value.numel() == self.s.numel():
            self.s.data.copy_(value.reshape_as(self.s))
            return
        if self.init_on_forward:
            raise ValueError(
                "LSQ runtime initialization cannot change scale parameter shape "
                f"from {tuple(self.s.shape)} to {tuple(value.shape)}."
            )
        self.s = t.nn.Parameter(value)

    def _init_from_legacy_lsq(self, x):
        if self.per_channel:
            init = x.abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5)
        else:
            init = x.abs().mean() * 2 / (self.thd_pos ** 0.5)
        init = t.where(t.isfinite(init) & (init > 0), init, t.ones_like(init))
        self._set_scale(init)

    def _init_from_trs_scale(self, x):
        if self.per_channel:
            reduce_dims = list(range(1, x.dim()))
        else:
            reduce_dims = None

        if self.all_positive:
            clip_scale = x.std(dim=reduce_dims) / math.sqrt(1 - 2 / math.pi) * 3.0
        else:
            clip_scale = x.std(dim=reduce_dims) * 3.0
        init = clip_scale / float(self.gamma)
        init = t.where(t.isfinite(init) & (init > 0), init, t.ones_like(init))
        if self.per_channel and x.dim() > 1:
            init = init.reshape(-1, *([1] * (x.dim() - 1)))
        self._set_scale(init)

    def _sync_initialized_state(self):
        if not self.training or not (dist.is_available() and dist.is_initialized()):
            return
        dist.broadcast(self.s.data, src=0)
        initialized = self.initialized.to(dtype=t.uint8)
        dist.broadcast(initialized, src=0)
        self.initialized.copy_(initialized.to(dtype=t.bool))

    def forward(self, x):
        input_dtype = x.dtype
        input_is_float = x.is_floating_point()
        if input_is_float:
            x = x.float()

        needs_init = self.init_on_forward and not bool(self.initialized) and (
            not self.init_only_on_training or self.training
        )
        if needs_init:
            self.init_from(x)
            self._sync_initialized_state()

        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s.float(), s_grad_scale)

        x = x / s_scale
        x = t.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        if input_is_float and x.dtype != input_dtype:
            x = x.to(dtype=input_dtype)
        return x
