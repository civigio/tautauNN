# coding: utf-8

"""
Tail ratio of one output node per true class: (events with score >= high) / (events with score >= low), by default
high = 0.99 and low = 0.75 on the HH node. Used at the end of the training (train_combined.py) and by
scripts/plot_outputs.py; only numpy is needed.
"""

from __future__ import annotations

import numpy as np

DEFAULT_THRESHOLDS = (0.75, 0.99)


def score_ratio_table(
    scores: np.ndarray,
    true_classes: np.ndarray,
    class_names: list[str],
    weights: dict[str, np.ndarray],
    thresholds: tuple[float, float] = DEFAULT_THRESHOLDS,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """
    *scores* are the scores of one node, *weights* maps a weighting name (e.g. "comp", "raw") to per-event weights.
    Returns {weighting: {class: {"n_low": ..., "n_high": ..., "ratio": ... or None if n_low is 0}}}.
    """
    low, high = thresholds
    assert low < high, "the thresholds must be (low, high)"
    table = {}
    for wname, w in weights.items():
        table[wname] = {}
        for c, name in enumerate(class_names):
            m = true_classes == c
            n_low = float(w[m & (scores >= low)].sum())
            n_high = float(w[m & (scores >= high)].sum())
            table[wname][name] = {"n_low": n_low, "n_high": n_high, "ratio": n_high / n_low if n_low > 0 else None}
    return table


def format_ratio(ratio: float | None) -> str:
    """3 significant digits, exact zero as 0, None (no event above the low threshold) as n/a."""
    if ratio is None:
        return "n/a"
    return "0" if ratio == 0 else f"{ratio:.3g}"


def format_score_ratio_table(
    table: dict[str, dict[str, dict[str, float | None]]],
    title: str,
    thresholds: tuple[float, float] = DEFAULT_THRESHOLDS,
) -> str:
    low, high = thresholds
    lines = [title, f"ratio = N(score >= {high:g}) / N(score >= {low:g}) per true class", ""]
    for wname, rows in table.items():
        lines.append(f"weights: {wname}")
        lines.append(f"  {'true class':<12s} {f'N>={low:g}':>14s} {f'N>={high:g}':>14s} {'ratio':>8s}")
        for name, r in rows.items():
            ratio = format_ratio(r["ratio"])
            lines.append(f"  {name:<12s} {r['n_low']:14.6g} {r['n_high']:14.6g} {ratio:>8s}")
        lines.append("")
    return "\n".join(lines)
