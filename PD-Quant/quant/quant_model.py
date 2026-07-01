import torch.nn as nn
from .quant_block import BaseQuantBlock, QuantActivation, QuantInvertedResidual, build_special_block
from .quant_layer import QuantModule, StraightThrough, UniformAffineQuantizer
from .fold_bn import StraightThrough as FoldStraightThrough
from .fold_bn import search_fold_and_remove_bn


class QuantModel(nn.Module):

    def __init__(self, model: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}, is_fusing=True):
        super().__init__()
        if is_fusing:
            search_fold_and_remove_bn(model)
            self.model = model
            self.quant_module_refactor(self.model, weight_quant_params, act_quant_params)
        else:
            self.model = model
            self.quant_module_refactor_wo_fuse(self.model, weight_quant_params, act_quant_params)
        self._refine_arch_specific_quant_points()

    def _refine_arch_specific_quant_points(self):
        # Pre-activation ResNet variants do not quantize the stem output directly.
        # The first quantization point should stay at the first block's pre-activation.
        if (hasattr(self.model, 'final_relu') or hasattr(self.model, 'final_act')) and not hasattr(self.model, 'relu'):
            if isinstance(getattr(self.model, 'conv1', None), QuantModule):
                self.model.conv1.disable_act_quant = True
        if hasattr(self.model, 'final_conv') and hasattr(self.model, 'stem'):
            stem_conv = getattr(self.model.stem, 'conv', None)
            if isinstance(stem_conv, QuantModule):
                stem_conv.disable_act_quant = True

    def quant_module_refactor(self, module: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        """
        Recursively replace the normal conv2d and Linear layer to QuantModule
        :param module: nn.Module with nn.Conv2d or nn.Linear in its children
        :param weight_quant_params: quantization parameters like n_bits for weight quantizer
        :param act_quant_params: quantization parameters like n_bits for activation quantizer
        """
        prev_quantmodule = None
        for name, child_module in module.named_children():
            special_block = build_special_block(child_module, weight_quant_params, act_quant_params)
            if special_block is not None:
                setattr(module, name, special_block)
                prev_quantmodule = None
            elif isinstance(child_module, (nn.Conv2d, nn.Linear)):
                setattr(module, name, QuantModule(child_module, weight_quant_params, act_quant_params))
                prev_quantmodule = getattr(module, name)

            elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                if prev_quantmodule is not None:
                    prev_quantmodule.activation_function = child_module
                    setattr(module, name, StraightThrough())
                else:
                    setattr(module, name, QuantActivation(child_module, act_quant_params))
                prev_quantmodule = None

            elif isinstance(child_module, (StraightThrough, FoldStraightThrough)):
                continue

            else:
                self.quant_module_refactor(child_module, weight_quant_params, act_quant_params)
                prev_quantmodule = None

    def quant_module_refactor_wo_fuse(self, module: nn.Module, weight_quant_params: dict = {}, act_quant_params: dict = {}):
        """
        Recursively replace the normal conv2d and Linear layer to QuantModule
        :param module: nn.Module with nn.Conv2d or nn.Linear in its children
        :param weight_quant_params: quantization parameters like n_bits for weight quantizer
        :param act_quant_params: quantization parameters like n_bits for activation quantizer
        """
        prev_quantmodule = None
        for name, child_module in module.named_children():
            special_block = build_special_block(child_module, weight_quant_params, act_quant_params)
            if special_block is not None:
                setattr(module, name, special_block)
                prev_quantmodule = None
            elif isinstance(child_module, (nn.Conv2d, nn.Linear)):
                setattr(module, name, QuantModule(child_module, weight_quant_params, act_quant_params))
                prev_quantmodule = getattr(module, name)

            elif isinstance(child_module, nn.BatchNorm2d):
                if prev_quantmodule is not None:
                    prev_quantmodule.norm_function = child_module
                    setattr(module, name, StraightThrough())
                else:
                    continue
            
            elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                if prev_quantmodule is not None:
                    prev_quantmodule.activation_function = child_module
                    setattr(module, name, StraightThrough())
                else:
                    setattr(module, name, QuantActivation(child_module, act_quant_params))
                prev_quantmodule = None

            elif isinstance(child_module, (StraightThrough, FoldStraightThrough)):
                continue

            else:
                self.quant_module_refactor_wo_fuse(child_module, weight_quant_params, act_quant_params)
                prev_quantmodule = None

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        for m in self.model.modules():
            if isinstance(m, (QuantModule, BaseQuantBlock)):
                m.set_quant_state(weight_quant, act_quant)

    def forward(self, input):
        return self.model(input)

    def set_regnetxms_group_act_scale(self, enabled: bool = True):
        configured = 0
        for stage_name in ('s1', 's2', 's3', 's4'):
            stage = getattr(self.model, stage_name, None)
            if stage is None:
                continue
            for block in stage.children():
                conv1 = getattr(block, 'conv1', None)
                conv2 = getattr(block, 'conv2', None)
                if not isinstance(conv1, QuantModule) or not isinstance(conv2, QuantModule):
                    continue
                groups = int(conv2.fwd_kwargs.get('groups', 1))
                group_count = groups if enabled and groups > 1 else None
                for conv in (conv1, conv2):
                    conv.act_quantizer.set_group_count(group_count)
                    if group_count is not None:
                        configured += 1
        return configured

    @staticmethod
    def _is_depthwise_quant_module(module: nn.Module) -> bool:
        if not isinstance(module, QuantModule):
            return False
        groups = int(module.fwd_kwargs.get('groups', 1))
        if groups <= 1 or module.weight.dim() != 4:
            return False
        in_channels = int(module.weight.shape[1]) * groups
        out_channels = int(module.weight.shape[0])
        return groups == in_channels == out_channels

    @staticmethod
    def _last_effective_quant_module(module: nn.Module):
        last_name = None
        last_module = None
        for name, child in module.named_modules():
            if isinstance(child, QuantModule) and not child.disable_act_quant:
                last_name = name
                last_module = child
        return last_name, last_module

    @staticmethod
    def _join_module_name(*parts: str) -> str:
        return '.'.join(part for part in parts if part != '')

    def _mobilenetv2_dw_adjacent_act_points(self):
        features = getattr(self.model, 'features', None)
        if features is None or not isinstance(features, nn.Sequential):
            return []

        points = []
        children = list(features.named_children())
        for idx, (feature_name, feature_module) in enumerate(children):
            if not isinstance(feature_module, QuantInvertedResidual):
                continue

            for conv_idx, conv_module in enumerate(feature_module.conv):
                if not self._is_depthwise_quant_module(conv_module):
                    continue

                group_count = int(conv_module.fwd_kwargs['groups'])
                if not conv_module.disable_act_quant:
                    points.append((
                        self._join_module_name('features', feature_name, 'conv', str(conv_idx)),
                        conv_module,
                        group_count,
                    ))

                if conv_idx > 0:
                    producer = feature_module.conv[conv_idx - 1]
                    if isinstance(producer, QuantModule) and not producer.disable_act_quant:
                        points.append((
                            self._join_module_name('features', feature_name, 'conv', str(conv_idx - 1)),
                            producer,
                            group_count,
                        ))
                elif idx > 0:
                    prev_feature_name, prev_feature = children[idx - 1]
                    if isinstance(prev_feature, BaseQuantBlock):
                        continue
                    producer_name, producer = self._last_effective_quant_module(prev_feature)
                    if producer is not None:
                        points.append((
                            self._join_module_name('features', prev_feature_name, producer_name),
                            producer,
                            group_count,
                        ))
        return points

    def set_mobilenetv2_dw_act_per_channel(self, enabled: bool = True):
        for module in self.model.modules():
            if isinstance(module, (QuantModule, BaseQuantBlock)) and hasattr(module, 'act_quantizer'):
                module.act_quantizer.set_group_count(None)

        if not enabled:
            return []

        configured = []
        seen = set()
        for name, module, group_count in self._mobilenetv2_dw_adjacent_act_points():
            if id(module) in seen:
                continue
            module.act_quantizer.set_group_count(group_count)
            configured.append((name, group_count))
            seen.add(id(module))
        return configured

    def set_first_last_layer_to_8bit(self):
        w_list, a_list = [], []
        for module in self.model.modules():
            if isinstance(module, UniformAffineQuantizer):
                if module.leaf_param:
                    a_list.append(module)
                else:
                    w_list.append(module)
        w_list[0].bitwidth_refactor(8)
        w_list[-1].bitwidth_refactor(8)
        'the image input has been in 0~255, set the last layer\'s input to 8-bit'
        a_list[-2].bitwidth_refactor(8)
        # a_list[0].bitwidth_refactor(8)

    def disable_network_output_quantization(self):
        module_list = []
        for m in self.model.modules():
            if isinstance(m, QuantModule):
                module_list += [m]
        module_list[-1].disable_act_quant = True
