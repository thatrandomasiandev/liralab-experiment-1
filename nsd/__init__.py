"""Null-space drift shared library.

Assumptions: NumPy/SciPy only at runtime; no silent truncation of preference data;
optimizers raise if they do not converge.
"""

from nsd.bt import fit_bt_exact, fit_bt_mle_truncated_legacy, sigmoid
from nsd.kappa import (
    fisher_matrix,
    kappa_abs,
    kappa_gated,
    kappa_ratio,
    unchecked_operator,
)

__all__ = [
    "fit_bt_exact",
    "fit_bt_mle_truncated_legacy",
    "sigmoid",
    "fisher_matrix",
    "unchecked_operator",
    "kappa_ratio",
    "kappa_abs",
    "kappa_gated",
]
