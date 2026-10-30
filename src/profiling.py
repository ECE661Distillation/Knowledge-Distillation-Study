"""Architecture cost for a single input; Conv2d/Linear only, FLOPs = 2 * MACs."""
import torch
from torch import nn


@torch.no_grad()
def model_cost(model):
    macs = 0
    hooks = []
    modes = {module: module.training for module in model.modules()}

    def count(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            kernel = module.kernel_size[0] * module.kernel_size[1]
            macs += output.numel() * kernel * (module.in_channels // module.groups)
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features

    try:
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hooks.append(module.register_forward_hook(count))
        model.eval()
        parameter = next(model.parameters())
        model(torch.zeros(1, 3, 32, 32, device=parameter.device, dtype=parameter.dtype))
    finally:
        for hook in hooks:
            hook.remove()
        for module, mode in modes.items():
            module.training = mode
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "conv_linear_macs": macs, "conv_linear_flops": 2 * macs,
            "flops_convention": "Conv2d/Linear only; 1 MAC = 2 FLOPs; excludes bias/BN/ReLU/pooling",
            "input_shape": [1, 3, 32, 32]}
