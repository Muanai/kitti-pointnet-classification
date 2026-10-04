from typing import List, Tuple, Dict, Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.utils.prune as prune
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def get_prunable_parameters(model) -> List[Tuple[Any, str]]:
    """
    Identify all weight tensors eligible for parameter pruning.
    Strictly restricted to Conv1D and Linear layers.
    Excludes biases and BatchNorm affine parameters (gamma, beta).
    """
    if not _HAS_TORCH:
        return []

    prunable = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            prunable.append((module, "weight"))
    return prunable


def apply_global_magnitude_pruning(model, prune_ratio: float) -> None:
    """
    Apply global unstructured magnitude pruning (L1 norm) across all prunable
    layers in the model.

    Args:
        model: PointNet PyTorch module.
        prune_ratio: Fraction of weights to prune in range [0.0, 1.0).
                     E.g., prune_ratio=0.5 prunes 50% lowest magnitude weights.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for pruning.")

    if prune_ratio <= 0.0:
        return

    prunable_params = get_prunable_parameters(model)
    prune.global_unstructured(
        prunable_params,
        pruning_method=prune.L1Unstructured,
        amount=prune_ratio,
    )


def rewind_weights(model, initial_state_dict: Dict[str, Any]) -> None:
    """
    Rewind surviving weights to their initial state W0 (epoch 0).
    Preserves the binary pruning mask so that pruned positions remain 0.

    Args:
        model: The pruned PointNet model.
        initial_state_dict: Checkpointed state_dict from epoch 0 initialization.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for weight rewinding.")

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                # If layer is pruned, PyTorch uses 'weight_orig' and 'weight_mask'
                key_orig = f"{name}.weight" if not name.startswith(".") else f"{name[1:]}.weight"
                if hasattr(module, "weight_orig"):
                    # Restore W0 into weight_orig; PyTorch automatically re-applies weight_mask
                    w0_val = initial_state_dict.get(key_orig)
                    if w0_val is not None:
                        module.weight_orig.copy_(w0_val.to(module.weight_orig.device))
                else:
                    w0_val = initial_state_dict.get(key_orig)
                    if w0_val is not None:
                        module.weight.copy_(w0_val.to(module.weight.device))


def compute_active_parameter_ratio(model) -> float:
    """
    Compute the fraction of non-zero parameters across all prunable layers.
    Returns value in [0.0, 1.0].
    """
    if not _HAS_TORCH:
        return 1.0

    total_params = 0
    active_params = 0

    for module, param_name in get_prunable_parameters(model):
        weight_tensor = getattr(module, param_name)
        total_params += weight_tensor.numel()
        active_params += int(torch.count_nonzero(weight_tensor).item())

    if total_params == 0:
        return 1.0

    return float(active_params / total_params)


def make_pruning_permanent(model) -> None:
    """
    Remove PyTorch pruning reparametrization hooks, making the zeroed weights
    permanent in module.weight.
    """
    if not _HAS_TORCH:
        return

    for module, param_name in get_prunable_parameters(model):
        if hasattr(module, f"{param_name}_mask"):
            prune.remove(module, param_name)
