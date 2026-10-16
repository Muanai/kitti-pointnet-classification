"""Cell definitions, level mappings, and key parsing for PointNet Double Sparsity."""

from typing import Dict, Tuple

D_RATIOS: Dict[int, float] = {
    0: 1.0,
    1: 0.5,
    2: 0.25,
    3: 0.125,
}

M_REMAINING: Dict[int, float] = {
    0: 1.0,
    1: 0.8,
    2: 0.5,
    3: 0.2,
}

_RATIO_TO_D: Dict[float, int] = {v: k for k, v in D_RATIOS.items()}

def cell_key(d_level: int, m_level: int) -> str:
    """Format cell key, e.g. d2_m1."""
    if d_level not in D_RATIOS:
        raise ValueError(f"Invalid d_level {d_level}; must be 0..3")
    if m_level not in M_REMAINING:
        raise ValueError(f"Invalid m_level {m_level}; must be 0..3")
    return f"d{d_level}_m{m_level}"

def parse_cell_key(key: str) -> Tuple[int, int]:
    """Parse cell key string like 'd2_m1' into (d_level, m_level)."""
    parts = key.lower().strip().split("_")
    if len(parts) != 2 or not parts[0].startswith("d") or not parts[1].startswith("m"):
        raise ValueError(f"Malformed cell key '{key}'; expected format 'd<0-3>_m<0-3>'")
    d_level = int(parts[0][1:])
    m_level = int(parts[1][1:])
    if d_level not in D_RATIOS or m_level not in M_REMAINING:
        raise ValueError(f"Levels out of range in '{key}'")
    return d_level, m_level

def ratio_to_d_level(ratio: float) -> int:
    """Convert float sparsity ratio (1.0, 0.5, 0.25, 0.125) to d_level 0..3."""
    for valid_ratio, lvl in _RATIO_TO_D.items():
        if abs(ratio - valid_ratio) < 1e-5:
            return lvl
    raise ValueError(f"Unsupported data ratio {ratio}; expected one of {list(D_RATIOS.values())}")

def m_name_to_level(name: str) -> int:
    """Convert model name ('m0', 'm1', 'm2', 'm3') to m_level 0..3."""
    clean = name.lower().strip()
    if not clean.startswith("m"):
        raise ValueError(f"Invalid model name '{name}'; expected 'm0'..'m3'")
    try:
        lvl = int(clean[1:])
    except ValueError:
        raise ValueError(f"Invalid model name '{name}'")
    if lvl not in M_REMAINING:
        raise ValueError(f"Model level {lvl} out of range; expected 0..3")
    return lvl
