"""Mask-aware checkpoint loader for PointNet models, handling dense and pruned weights."""

from pathlib import Path
from typing import Union, Dict, Any
import torch
import torch.nn.utils.prune as prune

from src.models.pointnet import PointNetMinimal

def load_pointnet_checkpoint(path: Union[str, Path]) -> PointNetMinimal:
    """
    Loads a PointNetMinimal checkpoint in evaluation mode.
    Correctly reconstructs pruned parameters with masks and bakes the pruned
    effective weights using prune.remove, ensuring strict=True validation.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    raw_data = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(raw_data, dict):
        if "model_state_dict" in raw_data:
            state_dict = raw_data["model_state_dict"]
        elif "state_dict" in raw_data:
            state_dict = raw_data["state_dict"]
        else:
            state_dict = raw_data
    else:
        raise ValueError(f"Unrecognized checkpoint format in {ckpt_path}")

    model = PointNetMinimal(num_classes=3)

    # Detect pruned modules that have weight_mask
    # Keys in state_dict might look like: "conv1.weight_orig", "conv1.weight_mask", etc.
    pruned_module_names = set()
    for k in state_dict.keys():
        if k.endswith(".weight_mask"):
            mod_name = k[:-len(".weight_mask")]
            pruned_module_names.add(mod_name)

    # Apply identity pruning on those modules so PyTorch registers weight_orig and weight_mask
    if pruned_module_names:
        for name, module in model.named_modules():
            if name in pruned_module_names:
                prune.identity(module, "weight")

    # Load state dict strictly
    model.load_state_dict(state_dict, strict=True)

    # Bake masks into weight by removing the pruning reparameterization
    if pruned_module_names:
        for name, module in model.named_modules():
            if name in pruned_module_names:
                prune.remove(module, "weight")

    model.eval()
    return model
