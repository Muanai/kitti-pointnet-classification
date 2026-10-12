from typing import List, Tuple, Dict, Any, Optional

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


def apply_cumulative_magnitude_pruning(model, prune_ratio_from_remaining: float) -> Dict[str, Any]:
    r"""
    Progressively prune a fraction of the currently remaining (active) weights globally.
    Guarantees monotonic mask accumulation: M_{t+1} = M_t \odot P_{t+1}, ensuring previously
    pruned weights are never resurrected.

    Args:
        model: PointNet PyTorch module.
        prune_ratio_from_remaining: Fraction of remaining active weights to prune in this round
                                    (e.g., 0.20 for Round 1, 0.375 for Round 2, 0.60 for Round 3).

    Returns:
        Dictionary mapping layer names to their updated boolean masks.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for pruning.")

    if prune_ratio_from_remaining <= 0.0:
        return {}

    prunable_params = get_prunable_parameters(model)
    if not prunable_params:
        return {}

    # 1. Gather all currently active (non-zero masked) weight values
    active_weight_list = []
    for module, param_name in prunable_params:
        if hasattr(module, f"{param_name}_mask"):
            mask = getattr(module, f"{param_name}_mask")
            weight_orig = getattr(module, f"{param_name}_orig")
            active_vals = weight_orig[mask.bool()].abs()
        else:
            weight = getattr(module, param_name)
            active_vals = weight.abs().view(-1)
        active_weight_list.append(active_vals.view(-1))

    all_active = torch.cat(active_weight_list)
    total_active = all_active.numel()
    if total_active == 0:
        return {}

    k = int(round(total_active * prune_ratio_from_remaining))
    if k <= 0:
        return {}
    if k >= total_active:
        k = total_active - 1

    # Find the magnitude threshold for the bottom k active weights
    kth_val, _ = torch.kthvalue(all_active, k)
    threshold = kth_val.item()

    # 2. Construct and apply cumulative masks
    updated_masks = {}
    for module, param_name in prunable_params:
        if hasattr(module, f"{param_name}_mask"):
            old_mask = getattr(module, f"{param_name}_mask")
            weight_orig = getattr(module, f"{param_name}_orig")
            # Prune active weights whose magnitude <= threshold
            new_surviving = (weight_orig.abs() > threshold) & old_mask.bool()
            old_mask.copy_(new_surviving.to(old_mask.dtype))
            # Update current weight buffer
            weight = getattr(module, param_name)
            weight.copy_(weight_orig * old_mask)
            updated_masks[str(module)] = old_mask
        else:
            weight = getattr(module, param_name)
            new_mask = (weight.abs() > threshold).to(weight.dtype)
            prune.CustomFromMask.apply(module, param_name, mask=new_mask)
            updated_masks[str(module)] = new_mask

    return updated_masks


def get_model_sparsity(model) -> float:
    """
    Compute total model sparsity across all prunable Conv1d and Linear layers.
    Returns fraction in [0.0, 1.0] where 0.0 is dense (100% weights active)
    and 0.8 is 80% sparse (20% weights active).
    """
    return 1.0 - compute_active_parameter_ratio(model)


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
                key_orig = f"{name}.weight" if not name.startswith(".") else f"{name[1:]}.weight"
                if hasattr(module, "weight_orig"):
                    w0_val = initial_state_dict.get(key_orig)
                    if w0_val is not None:
                        module.weight_orig.copy_(w0_val.to(module.weight_orig.device))
                        if hasattr(module, "weight_mask"):
                            module.weight.copy_(module.weight_orig * module.weight_mask)
                else:
                    w0_val = initial_state_dict.get(key_orig)
                    if w0_val is not None:
                        module.weight.copy_(w0_val.to(module.weight.device))


def compute_active_parameter_ratio(model) -> float:
    """
    Compute the fraction of active (unmasked) parameters across all prunable layers.
    Returns value in [0.0, 1.0].
    """
    if not _HAS_TORCH:
        return 1.0

    total_params = 0
    active_params = 0

    for module, param_name in get_prunable_parameters(model):
        if hasattr(module, f"{param_name}_mask"):
            mask = getattr(module, f"{param_name}_mask")
            total_params += mask.numel()
            active_params += int(torch.count_nonzero(mask).item())
        else:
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
