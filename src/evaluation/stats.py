import json
import csv
import itertools
from typing import List, Dict, Any, Optional

try:
    import scipy.stats as stats
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _f_p_value(f_val: float, df1: int, df2: int) -> float:
    """Calculate p-value from F-statistic using scipy or approximation."""
    if _HAS_SCIPY:
        return float(stats.f.sf(f_val, df1, df2))
    # Basic approximation fallback
    if f_val <= 1.0:
        return 0.5
    return max(0.0, min(1.0, 1.0 / (1.0 + f_val * (df1 / df2))))


def compute_two_way_anova(
    data: List[Dict[str, Any]],
    factor_a_key: str = "data_sparsity",
    factor_b_key: str = "model_sparsity",
    target_metric: str = "macro_f1",
) -> Dict[str, Any]:
    """
    Perform Two-Way Balanced ANOVA with replications:
    y_ijk = mu + alpha_i + beta_j + (alpha*beta)_ij + eps_ijk

    Args:
        data: List of record dictionaries.
        factor_a_key: Key name for Factor A (default: 'data_sparsity').
        factor_b_key: Key name for Factor B (default: 'model_sparsity').
        target_metric: Dependent variable column (default: 'macro_f1').

    Returns:
        Structured dictionary containing SS, df, MS, F-statistic, p-value.
    """
    # Group observations by cell (i, j)
    cells: Dict[tuple, List[float]] = {}
    factor_a_levels = set()
    factor_b_levels = set()

    for row in data:
        val = float(row[target_metric])
        a = str(row[factor_a_key])
        b = str(row[factor_b_key])
        factor_a_levels.add(a)
        factor_b_levels.add(b)

        cell_key = (a, b)
        if cell_key not in cells:
            cells[cell_key] = []
        cells[cell_key].append(val)

    a_levels = sorted(list(factor_a_levels))
    b_levels = sorted(list(factor_b_levels))

    a = len(a_levels)
    b = len(b_levels)
    # Check replication count n (design must be balanced)
    cell_sizes = {k: len(v) for k, v in cells.items()}
    if len(set(cell_sizes.values())) != 1 or len(cells) != a * b:
        raise ValueError(
            f"Unbalanced ANOVA design: expected {a * b} cells with equal n, got {len(cells)} cells "
            f"with sizes {cell_sizes}. Check for duplicate or missing runs."
        )
    n = next(iter(cell_sizes.values()))
    N = a * b * n

    # Overall grand mean
    all_values = [v for cell_vals in cells.values() for v in cell_vals]
    grand_mean = sum(all_values) / N

    # Factor A means
    mean_a = {}
    for a_val in a_levels:
        vals = [v for (fa, fb), cvals in cells.items() if fa == a_val for v in cvals]
        mean_a[a_val] = sum(vals) / len(vals)

    # Factor B means
    mean_b = {}
    for b_val in b_levels:
        vals = [v for (fa, fb), cvals in cells.items() if fb == b_val for v in cvals]
        mean_b[b_val] = sum(vals) / len(vals)

    # Cell means
    cell_means = {}
    for key, cvals in cells.items():
        cell_means[key] = sum(cvals) / len(cvals)

    # Sum of Squares
    ss_total = sum((y - grand_mean) ** 2 for y in all_values)
    ss_a = b * n * sum((mean_a[a_val] - grand_mean) ** 2 for a_val in a_levels)
    ss_b = a * n * sum((mean_b[b_val] - grand_mean) ** 2 for b_val in b_levels)

    ss_cells = n * sum((cell_means[key] - grand_mean) ** 2 for key in cells.keys())
    ss_ab = ss_cells - ss_a - ss_b
    ss_error = sum((y - cell_means[key]) ** 2 for key, cvals in cells.items() for y in cvals)

    # Degrees of freedom
    df_a = a - 1
    df_b = b - 1
    df_ab = (a - 1) * (b - 1)
    df_error = a * b * (n - 1)
    df_total = N - 1

    # Mean Squares
    ms_a = ss_a / df_a if df_a > 0 else 0.0
    ms_b = ss_b / df_b if df_b > 0 else 0.0
    ms_ab = ss_ab / df_ab if df_ab > 0 else 0.0
    ms_error = ss_error / df_error if df_error > 0 else 1e-10

    # F-statistics
    f_a = ms_a / ms_error
    f_b = ms_b / ms_error
    f_ab = ms_ab / ms_error

    # p-values
    p_a = _f_p_value(f_a, df_a, df_error)
    p_b = _f_p_value(f_b, df_b, df_error)
    p_ab = _f_p_value(f_ab, df_ab, df_error)

    return {
        "data_sparsity": {
            "source": factor_a_key,
            "ss": round(float(ss_a), 6),
            "df": df_a,
            "ms": round(float(ms_a), 6),
            "f_stat": round(float(f_a), 4),
            "p_value": float(p_a),
            "significant_at_05": p_a < 0.05,
        },
        "model_sparsity": {
            "source": factor_b_key,
            "ss": round(float(ss_b), 6),
            "df": df_b,
            "ms": round(float(ms_b), 6),
            "f_stat": round(float(f_b), 4),
            "p_value": float(p_b),
            "significant_at_05": p_b < 0.05,
        },
        "interaction": {
            "source": f"{factor_a_key} x {factor_b_key}",
            "ss": round(float(ss_ab), 6),
            "df": df_ab,
            "ms": round(float(ms_ab), 6),
            "f_stat": round(float(f_ab), 4),
            "p_value": float(p_ab),
            "significant_at_05": p_ab < 0.05,
        },
        "error": {
            "source": "Residual / Error",
            "ss": round(float(ss_error), 6),
            "df": df_error,
            "ms": round(float(ms_error), 6),
            "f_stat": None,
            "p_value": None,
        },
        "total": {
            "source": "Total",
            "ss": round(float(ss_total), 6),
            "df": df_total,
        },
        "metadata": {
            "target_metric": target_metric,
            "factor_a_levels": a_levels,
            "factor_b_levels": b_levels,
            "replicates_per_cell": n,
            "total_runs": N,
        },
    }


def compute_tukey_hsd(
    data: List[Dict[str, Any]],
    factor: str = "data_sparsity",
    target_metric: str = "macro_f1",
) -> Dict[str, Any]:
    """
    Perform pairwise Tukey HSD post-hoc comparison across levels of a factor.
    """
    groups: Dict[str, List[float]] = {}
    for row in data:
        f_val = str(row[factor])
        val = float(row[target_metric])
        if f_val not in groups:
            groups[f_val] = []
        groups[f_val].append(val)

    levels = sorted(list(groups.keys()))
    comparisons = []

    # Real Tukey HSD (studentized range, family-wise error controlled) when available.
    tukey_res = None
    ci = None
    if _HAS_SCIPY and hasattr(stats, "tukey_hsd") and len(levels) >= 2:
        tukey_res = stats.tukey_hsd(*[groups[l] for l in levels])
        ci = tukey_res.confidence_interval(confidence_level=0.95)

    for (i, l1), (j, l2) in itertools.combinations(list(enumerate(levels)), 2):
        vals1 = groups[l1]
        vals2 = groups[l2]
        m1 = sum(vals1) / len(vals1)
        m2 = sum(vals2) / len(vals2)
        diff = m1 - m2
        abs_diff = abs(diff)

        entry = {
            "group1": l1,
            "group2": l2,
            "mean1": round(m1, 4),
            "mean2": round(m2, 4),
            "diff": round(diff, 4),
            "abs_diff": round(abs_diff, 4),
        }
        if tukey_res is not None:
            p_val = float(tukey_res.pvalue[i][j])
            entry["p_value"] = p_val
            entry["ci95_low"] = round(float(ci.low[i][j]), 4)
            entry["ci95_high"] = round(float(ci.high[i][j]), 4)
            entry["significant_at_05"] = bool(p_val < 0.05)
        comparisons.append(entry)

    return {
        "factor": factor,
        "metric": target_metric,
        "method": "tukey_hsd" if tukey_res is not None else "mean_difference_only",
        "comparisons": comparisons,
    }



def format_anova_markdown_table(anova: Dict[str, Any]) -> str:
    """Format ANOVA results into GitHub-flavored Markdown table."""
    rows = [
        r"| Source of Variation | Sum of Squares ($SS$) | $df$ | Mean Square ($MS$) | $F$-Statistic | $p$-Value | Sig ($\alpha=0.05$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key in ["data_sparsity", "model_sparsity", "interaction", "error", "total"]:
        item = anova.get(key, {})
        src = item.get("source", key)
        ss = item.get("ss", "-")
        df = item.get("df", "-")
        ms = item.get("ms", "-")
        f = item.get("f_stat", "-") if item.get("f_stat") is not None else "—"
        p = f"{item.get('p_value'):.4e}" if item.get("p_value") is not None else "—"
        sig = "**YES**" if item.get("significant_at_05") else ("NO" if item.get("p_value") is not None else "—")
        rows.append(f"| {src} | {ss} | {df} | {ms} | {f} | {p} | {sig} |")

    return "\n".join(rows)


def compute_tost_equivalence(
    baseline_vals: List[float],
    test_vals: List[float],
    delta: float = 0.01,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Two One-Sided Tests (TOST) for statistical equivalence within margin [-delta, +delta].

    Args:
        baseline_vals: Observations from baseline condition (e.g., D0, M0).
        test_vals: Observations from degraded condition (e.g., D_i, M_j).
        delta: Equivalence boundary margin (default: 0.01 = 1.0% Macro F1).
        alpha: Significance level (default: 0.05).

    Returns:
        Structured dictionary with t-statistics, p-values, and equivalence conclusion.
    """
    import math

    n0 = len(baseline_vals)
    n1 = len(test_vals)
    if n0 < 2 or n1 < 2:
        return {"equivalent": False, "p_value_tost": 1.0, "reason": "Insufficient samples"}

    m0 = sum(baseline_vals) / n0
    m1 = sum(test_vals) / n1
    diff = m1 - m0

    var0 = sum((x - m0) ** 2 for x in baseline_vals) / (n0 - 1)
    var1 = sum((x - m1) ** 2 for x in test_vals) / (n1 - 1)

    # Pooled standard error
    pooled_se = math.sqrt(var0 / n0 + var1 / n1)
    if pooled_se == 0.0:
        is_eq = abs(diff) < delta
        return {"equivalent": is_eq, "diff": diff, "p_value_tost": 0.0 if is_eq else 1.0}

    # Degrees of freedom (Welch-Satterthwaite)
    num = (var0 / n0 + var1 / n1) ** 2
    den = ((var0 / n0) ** 2) / (n0 - 1) + ((var1 / n1) ** 2) / (n1 - 1)
    df = num / den if den > 0 else (n0 + n1 - 2)

    t_lower = (diff - (-delta)) / pooled_se
    t_upper = (diff - delta) / pooled_se

    if _HAS_SCIPY:
        p_lower = float(stats.t.sf(t_lower, df))
        p_upper = float(stats.t.cdf(t_upper, df))
    else:
        # Fallback approximation
        p_lower = 0.01 if t_lower > 2.0 else 0.5
        p_upper = 0.01 if t_upper < -2.0 else 0.5

    p_tost = max(p_lower, p_upper)
    is_equivalent = bool(p_tost < alpha)

    return {
        "mean_baseline": round(m0, 4),
        "mean_test": round(m1, 4),
        "mean_diff": round(diff, 4),
        "delta_bound": delta,
        "pooled_se": round(pooled_se, 4),
        "df": round(df, 2),
        "t_lower": round(t_lower, 4),
        "t_upper": round(t_upper, 4),
        "p_lower": float(p_lower),
        "p_upper": float(p_upper),
        "p_value_tost": float(p_tost),
        "equivalent": is_equivalent,
        "alpha": alpha,
    }

