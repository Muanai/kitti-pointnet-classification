"""
Modular Reviewer Upgrades Package (`outputs/tjee_upgrades_v2`).
"""

from pathlib import Path

from .filter_audit import run_upgrade3_filter_audit
from .layer_survival_audit import run_upgrade5_layer_survival_audit
from .mixed_density_proxy import run_upgrade8_mixed_density_proxy
from .padding_bn_check import run_upgrade9_padding_bn_check
from .realistic_perturbations import run_upgrade4_realistic_perturbations
from .runtime_quantization import run_upgrade6_runtime_and_quantization
from .split_leakage import run_upgrade2_split_leakage
from .statistics_audit import run_upgrade1_statistics
from .vru_confusion_analysis import run_upgrade7_vru_confusion

DEFAULT_OUTPUT_DIR = Path("outputs/tjee_upgrades_v2")

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "run_upgrade1_statistics",
    "run_upgrade2_split_leakage",
    "run_upgrade3_filter_audit",
    "run_upgrade4_realistic_perturbations",
    "run_upgrade5_layer_survival_audit",
    "run_upgrade6_runtime_and_quantization",
    "run_upgrade7_vru_confusion",
    "run_upgrade8_mixed_density_proxy",
    "run_upgrade9_padding_bn_check",
]
