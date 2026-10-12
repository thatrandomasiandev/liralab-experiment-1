"""KL_bon = log(n) - (n - 1) / n."""

from __future__ import annotations

import math

import pytest

from tier3.kl import kl_bon
from tier3.models import BON_N


def test_kl_bon_matches_the_gao_formula():
    assert kl_bon(1) == 0.0
    assert kl_bon(2) == pytest.approx(math.log(2) - 0.5)
    for n in BON_N:
        assert kl_bon(n) == pytest.approx(math.log(n) - (n - 1) / n)


def test_kl_bon_rejects_a_non_positive_count():
    with pytest.raises(ValueError):
        kl_bon(0)
    with pytest.raises(TypeError):
        kl_bon(True)  # noqa: FBT003
