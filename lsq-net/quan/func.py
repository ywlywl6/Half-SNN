import torch as t

from .quantizer import IdentityQuan


def _is_identity_quan(module):
    return isinstance(module, IdentityQuan)


class QuanConv2d(t.nn.Conv2d):
    def __init__(self, m: t.nn.Conv2d, quan_w_fn=None, quan_a_fn=None):
        assert type(m) == t.nn.Conv2d
        super().__init__(m.in_channels, m.out_channels, m.kernel_size,
                         stride=m.stride,
                         padding=m.padding,
                         dilation=m.dilation,
                         groups=m.groups,
                         bias=True if m.bias is not None else False,
                         padding_mode=m.padding_mode)
        self.quan_w_fn = quan_w_fn
        self.quan_a_fn = quan_a_fn

        self.weight = t.nn.Parameter(m.weight.detach())
        self.quan_w_fn.init_from(m.weight)
        if getattr(self.quan_a_fn, 'is_trs_quantizer', False):
            self.quan_a_fn.init_only_on_training = True
        if m.bias is not None:
            self.bias = t.nn.Parameter(m.bias.detach())

        self.weight_quantized = not _is_identity_quan(self.quan_w_fn)
        self.activation_quantized = not _is_identity_quan(self.quan_a_fn)
        self.tracks_weight_transition = (
            self.weight_quantized and getattr(self.quan_w_fn, 'is_trs_quantizer', False)
        )
        if self.tracks_weight_transition:
            self.register_buffer('prev_w_discrete', t.zeros_like(self.weight))
            self.register_buffer('has_prev_w_discrete', t.tensor(False))

    def _quantize_weight(self):
        if hasattr(self.quan_w_fn, 'quantize_with_indices'):
            quantized_weight, discrete_weight = self.quan_w_fn.quantize_with_indices(self.weight)
        else:
            quantized_weight = self.quan_w_fn(self.weight)
            discrete_weight = None

        if self.training and self.tracks_weight_transition and discrete_weight is not None:
            if bool(self.has_prev_w_discrete):
                transition = discrete_weight.ne(self.prev_w_discrete)
            else:
                transition = t.zeros_like(discrete_weight, dtype=t.bool)
                self.has_prev_w_discrete.fill_(True)
            setattr(self.weight, 'transition', transition.float())
            self.prev_w_discrete.copy_(discrete_weight.detach())

        return quantized_weight

    def forward(self, x):
        quantized_weight = self._quantize_weight()
        quantized_act = self.quan_a_fn(x)
        return self._conv_forward(quantized_act, quantized_weight, self.bias)

    def reset_trs_state(self):
        if self.tracks_weight_transition:
            self.prev_w_discrete.zero_()
            self.has_prev_w_discrete.zero_()


class QuanLinear(t.nn.Linear):
    def __init__(self, m: t.nn.Linear, quan_w_fn=None, quan_a_fn=None):
        assert type(m) == t.nn.Linear
        super().__init__(m.in_features, m.out_features,
                         bias=True if m.bias is not None else False)
        self.quan_w_fn = quan_w_fn
        self.quan_a_fn = quan_a_fn

        self.weight = t.nn.Parameter(m.weight.detach())
        self.quan_w_fn.init_from(m.weight)
        if getattr(self.quan_a_fn, 'is_trs_quantizer', False):
            self.quan_a_fn.init_only_on_training = True
        if m.bias is not None:
            self.bias = t.nn.Parameter(m.bias.detach())

        self.weight_quantized = not _is_identity_quan(self.quan_w_fn)
        self.activation_quantized = not _is_identity_quan(self.quan_a_fn)
        self.tracks_weight_transition = (
            self.weight_quantized and getattr(self.quan_w_fn, 'is_trs_quantizer', False)
        )
        if self.tracks_weight_transition:
            self.register_buffer('prev_w_discrete', t.zeros_like(self.weight))
            self.register_buffer('has_prev_w_discrete', t.tensor(False))

    def _quantize_weight(self):
        if hasattr(self.quan_w_fn, 'quantize_with_indices'):
            quantized_weight, discrete_weight = self.quan_w_fn.quantize_with_indices(self.weight)
        else:
            quantized_weight = self.quan_w_fn(self.weight)
            discrete_weight = None

        if self.training and self.tracks_weight_transition and discrete_weight is not None:
            if bool(self.has_prev_w_discrete):
                transition = discrete_weight.ne(self.prev_w_discrete)
            else:
                transition = t.zeros_like(discrete_weight, dtype=t.bool)
                self.has_prev_w_discrete.fill_(True)
            setattr(self.weight, 'transition', transition.float())
            self.prev_w_discrete.copy_(discrete_weight.detach())

        return quantized_weight

    def forward(self, x):
        quantized_weight = self._quantize_weight()
        quantized_act = self.quan_a_fn(x)
        return t.nn.functional.linear(quantized_act, quantized_weight, self.bias)

    def reset_trs_state(self):
        if self.tracks_weight_transition:
            self.prev_w_discrete.zero_()
            self.has_prev_w_discrete.zero_()


def reset_trs_state(model):
    for module in model.modules():
        if hasattr(module, 'reset_trs_state'):
            module.reset_trs_state()


def has_trs_quantizer(model):
    for module in model.modules():
        if getattr(module, 'is_trs_quantizer', False):
            return True
        if isinstance(module, (QuanConv2d, QuanLinear)):
            if getattr(module.quan_w_fn, 'is_trs_quantizer', False):
                return True
            if getattr(module.quan_a_fn, 'is_trs_quantizer', False):
                return True
    return False


def has_runtime_init_quantizer(model):
    for module in model.modules():
        if getattr(module, 'is_trs_quantizer', False):
            return True
        if bool(getattr(module, 'init_on_forward', False)):
            return True
        if isinstance(module, (QuanConv2d, QuanLinear)):
            for quantizer in (module.quan_w_fn, module.quan_a_fn):
                if getattr(quantizer, 'is_trs_quantizer', False):
                    return True
                if bool(getattr(quantizer, 'init_on_forward', False)):
                    return True
    return False


def has_uninitialized_trs_activation_quantizer(model):
    for module in model.modules():
        if getattr(module, 'is_trs_quantizer', False) and hasattr(module, 'initialized'):
            if not bool(module.initialized):
                return True
        if isinstance(module, (QuanConv2d, QuanLinear)):
            quantizer = module.quan_a_fn
            if getattr(quantizer, 'is_trs_quantizer', False) and hasattr(quantizer, 'initialized'):
                if not bool(quantizer.initialized):
                    return True
    return False


def has_uninitialized_train_only_quantizer(model):
    for module in model.modules():
        if hasattr(module, 'initialized') and bool(getattr(module, 'init_only_on_training', False)):
            if getattr(module, 'is_trs_quantizer', False) or bool(getattr(module, 'init_on_forward', False)):
                if not bool(module.initialized):
                    return True
        if isinstance(module, (QuanConv2d, QuanLinear)):
            quantizer = module.quan_a_fn
            if hasattr(quantizer, 'initialized') and bool(getattr(quantizer, 'init_only_on_training', False)):
                if getattr(quantizer, 'is_trs_quantizer', False) or bool(getattr(quantizer, 'init_on_forward', False)):
                    if not bool(quantizer.initialized):
                        return True
    return False


QuanModuleMapping = {
    t.nn.Conv2d: QuanConv2d,
    t.nn.Linear: QuanLinear
}
