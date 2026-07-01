import torch as t

from .quantizer import Quantizer


def _gradient_scale(x, scale):
    if scale is None:
        return x
    y_out = x
    y_grad = x * float(scale)
    return (y_out - y_grad).detach() + y_grad


def _round_pass(x):
    y = x.round()
    return (y - x).detach() + x


class FastSnnActQuan(Quantizer):
    """Fast-SNN uniform activation quantizer.

    This matches the released Fast-SNN ImageNet QuantReLU math:
    relu/clamp to [0, alpha], quantize to T + 1 levels with T = level - 1,
    then rescale by alpha. We keep it as a standalone quantizer so ResNetMS can
    reuse the existing lsq-net consumer-side insertion path.
    """

    def __init__(
        self,
        bit=None,
        all_positive=True,
        symmetric=False,
        per_channel=False,
        level=None,
        alpha_init=6.0,
        trainable=True,
        grad_scale=None,
    ):
        super().__init__(bit)
        if not all_positive:
            raise ValueError("Fast-SNN activation quantizer requires all_positive=True.")
        if symmetric:
            raise ValueError("Fast-SNN activation quantizer does not support symmetric=True.")
        if per_channel:
            raise ValueError("Fast-SNN activation quantizer currently supports scalar alpha only.")
        if level is not None:
            if isinstance(level, bool) or int(level) != level:
                raise ValueError("Fast-SNN activation level must be an integer.")
            level = int(level)
            if level < 2:
                raise ValueError("Fast-SNN activation level must be at least 2.")
        elif bit is not None:
            level = 2 ** int(bit)
        else:
            raise ValueError("Fast-SNN activation quantizer requires bit or level.")
        if float(alpha_init) <= 0:
            raise ValueError("Fast-SNN activation alpha_init must be positive.")

        self.bit = bit
        self.level = level
        self.all_positive = all_positive
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.trainable = bool(trainable)
        self.grad_scale = grad_scale
        alpha = t.tensor(float(alpha_init))
        if self.trainable:
            self.act_alpha = t.nn.Parameter(alpha)
        else:
            self.register_buffer("act_alpha", alpha)

    def init_from(self, x, *args, **kwargs):
        return None

    def _alpha(self):
        alpha = self.act_alpha.float()
        alpha = _gradient_scale(alpha, self.grad_scale)
        return alpha.abs() + 1e-6

    def forward(self, x):
        input_dtype = x.dtype
        input_is_float = x.is_floating_point()
        if input_is_float:
            x = x.float()

        alpha = self._alpha()
        steps = float(self.level - 1)
        x = (x / alpha).clamp(0.0, 1.0)
        x = _round_pass(x * steps) / steps
        x = x * alpha
        if input_is_float and x.dtype != input_dtype:
            x = x.to(dtype=input_dtype)
        return x
