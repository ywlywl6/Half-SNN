import math
from typing import List, Optional

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer, required


def _trs_sgd(
    params: List[Tensor],
    d_p_list: List[Tensor],
    momentum_buffer_list: List[Optional[Tensor]],
    lr_scales: List[Tensor],
    ema_transitions: List[Tensor],
    state_steps: List[int],
    *,
    weight_decay: float,
    momentum: float,
    lr: float,
    dampening: float,
    nesterov: bool,
    momentum_tr: float,
    alpha: float,
):
    for i, param in enumerate(params):
        d_p = d_p_list[i]
        lr_scale = lr_scales[i]
        ema_transition = ema_transitions[i]
        step = state_steps[i]

        if weight_decay != 0:
            d_p = d_p.add(param, alpha=weight_decay)

        if momentum != 0:
            buf = momentum_buffer_list[i]
            if buf is None:
                buf = torch.clone(d_p).detach()
                momentum_buffer_list[i] = buf
            else:
                buf.mul_(momentum).add_(d_p, alpha=1 - dampening)

            if nesterov:
                d_p = d_p.add(buf, alpha=momentum)
            else:
                d_p = buf

        if momentum_tr == 0 or not hasattr(param, 'transition'):
            lr_new = lr
        else:
            if step == 1:
                lr_new = alpha
            else:
                ema_transition.mul_(momentum_tr).add_(
                    param.transition.sum() / param.numel(), alpha=1 - momentum_tr
                )
                update = lr_scale * lr / (ema_transition + 1e-8)
                lr_scale.mul_(momentum_tr).add_(update, alpha=1 - momentum_tr)
                lr_new = alpha * lr_scale

        setattr(param, 'd_p', d_p.clone())
        param.add_(d_p, alpha=-lr_new)


class TRSSGD(Optimizer):
    def __init__(
        self,
        params,
        lr=required,
        momentum=0,
        dampening=0,
        weight_decay=0,
        nesterov=False,
        momentum_tr=0,
        alpha=None,
    ):
        if lr is not required and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if alpha is not None and alpha < 0.0:
            raise ValueError(f"Invalid alpha value: {alpha}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            momentum_tr=momentum_tr,
            alpha=lr if alpha is None else alpha,
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)

    def monitor_values(self):
        values = {}
        trs_group = next((group for group in self.param_groups if group.get('momentum_tr', 0) != 0), None)
        base_group = next((group for group in self.param_groups if group.get('momentum_tr', 0) == 0), None)

        if base_group is not None:
            values['LR'] = base_group['lr']
        elif trs_group is not None:
            values['LR'] = trs_group.get('alpha', 0.0)

        if trs_group is not None:
            values['TargetTR'] = trs_group['lr']
            for p in trs_group['params']:
                state = self.state.get(p)
                if state and 'lr_scale' in state:
                    values['QuantLR'] = state['lr_scale'].item() * trs_group.get('alpha', 0.0)
                    values['RunningTR'] = state['EMA_transition'].item()
                    break

        return values

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            d_p_list = []
            momentum_buffer_list = []
            lr_scales = []
            ema_transitions = []
            state_steps = []

            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            momentum_tr = group['momentum_tr']
            alpha = group['alpha']
            lr = group['lr']

            for p in group['params']:
                if p.grad is None:
                    continue

                params_with_grad.append(p)
                d_p_list.append(p.grad)
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['lr_scale'] = torch.ones_like(p.view(-1)[0], memory_format=torch.preserve_format)
                    state['EMA_transition'] = torch.ones_like(
                        p.view(-1)[0], memory_format=torch.preserve_format
                    ) * lr

                if 'momentum_buffer' not in state:
                    momentum_buffer_list.append(None)
                else:
                    momentum_buffer_list.append(state['momentum_buffer'])

                lr_scales.append(state['lr_scale'])
                ema_transitions.append(state['EMA_transition'])
                state['step'] += 1
                state_steps.append(state['step'])

            _trs_sgd(
                params_with_grad,
                d_p_list,
                momentum_buffer_list,
                lr_scales,
                ema_transitions,
                state_steps,
                weight_decay=weight_decay,
                momentum=momentum,
                lr=lr,
                dampening=dampening,
                nesterov=nesterov,
                momentum_tr=momentum_tr,
                alpha=alpha,
            )

            for p, momentum_buffer in zip(params_with_grad, momentum_buffer_list):
                self.state[p]['momentum_buffer'] = momentum_buffer

        return loss


def _trs_adam(
    params: List[Tensor],
    grads: List[Tensor],
    exp_avgs: List[Tensor],
    exp_avg_sqs: List[Tensor],
    max_exp_avg_sqs: List[Optional[Tensor]],
    lr_scales: List[Tensor],
    ema_transitions: List[Tensor],
    state_steps: List[int],
    *,
    amsgrad: bool,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
    momentum_tr: float,
    alpha: float,
):
    for i, param in enumerate(params):
        grad = grads[i]
        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        step = state_steps[i]
        lr_scale = lr_scales[i]
        ema_transition = ema_transitions[i]

        bias_correction1 = 1 - beta1 ** step
        bias_correction2 = 1 - beta2 ** step

        if weight_decay != 0:
            grad = grad.add(param, alpha=weight_decay)

        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad.conj(), value=1 - beta2)

        if amsgrad:
            torch.maximum(max_exp_avg_sqs[i], exp_avg_sq, out=max_exp_avg_sqs[i])
            denom = (max_exp_avg_sqs[i].sqrt() / math.sqrt(bias_correction2)).add_(eps)
        else:
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

        if momentum_tr == 0 or not hasattr(param, 'transition'):
            lr_new = lr
        else:
            if step == 1:
                lr_new = alpha
            else:
                ema_transition.mul_(momentum_tr).add_(
                    param.transition.sum() / param.numel(), alpha=1 - momentum_tr
                )
                update = lr_scale * lr / (ema_transition + 1e-8)
                lr_scale.mul_(momentum_tr).add_(update, alpha=1 - momentum_tr)
                lr_new = alpha * lr_scale

        step_size = lr_new / bias_correction1
        d_p = exp_avg / denom / bias_correction1
        setattr(param, 'd_p', d_p.clone())
        param.addcdiv_(exp_avg, denom, value=-step_size)


class TRSAdam(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
        momentum_tr=0,
        alpha=None,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if alpha is not None and alpha < 0.0:
            raise ValueError(f"Invalid alpha value: {alpha}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            momentum_tr=momentum_tr,
            alpha=lr if alpha is None else alpha,
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)

    def monitor_values(self):
        values = {}
        trs_group = next((group for group in self.param_groups if group.get('momentum_tr', 0) != 0), None)
        base_group = next((group for group in self.param_groups if group.get('momentum_tr', 0) == 0), None)

        if base_group is not None:
            values['LR'] = base_group['lr']
        elif trs_group is not None:
            values['LR'] = trs_group.get('alpha', 0.0)

        if trs_group is not None:
            values['TargetTR'] = trs_group['lr']
            for p in trs_group['params']:
                state = self.state.get(p)
                if state and 'lr_scale' in state:
                    values['QuantLR'] = state['lr_scale'].item() * trs_group.get('alpha', 0.0)
                    values['RunningTR'] = state['EMA_transition'].item()
                    break

        return values

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            lr_scales = []
            ema_transitions = []
            state_steps = []

            amsgrad = group['amsgrad']
            beta1, beta2 = group['betas']
            momentum_tr = group['momentum_tr']
            alpha = group['alpha']
            lr = group['lr']
            weight_decay = group['weight_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError('TRSAdam does not support sparse gradients.')

                params_with_grad.append(p)
                grads.append(p.grad)
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['lr_scale'] = torch.ones_like(p.view(-1)[0], memory_format=torch.preserve_format)
                    state['EMA_transition'] = torch.ones_like(
                        p.view(-1)[0], memory_format=torch.preserve_format
                    ) * lr
                    if amsgrad:
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])
                if amsgrad:
                    max_exp_avg_sqs.append(state['max_exp_avg_sq'])
                else:
                    max_exp_avg_sqs.append(None)

                lr_scales.append(state['lr_scale'])
                ema_transitions.append(state['EMA_transition'])
                state['step'] += 1
                state_steps.append(state['step'])

            _trs_adam(
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                lr_scales,
                ema_transitions,
                state_steps,
                amsgrad=amsgrad,
                beta1=beta1,
                beta2=beta2,
                lr=lr,
                weight_decay=weight_decay,
                eps=eps,
                momentum_tr=momentum_tr,
                alpha=alpha,
            )

        return loss
