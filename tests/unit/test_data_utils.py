"""Reference energies (E0s) from compute_average_E0s."""

import numpy as np
import pytest

from mace.data import utils as data_utils
from mace.data.utils import compute_average_E0s
from mace.tools import AtomicNumberTable


# ---------------------------------------------------------------------------
# compute_average_E0s
# ---------------------------------------------------------------------------


def make_config(numbers, energy):
    numbers = np.array(numbers)
    return data_utils.Configuration(
        atomic_numbers=numbers,
        positions=np.zeros((len(numbers), 3)),
        properties={"energy": energy},
        property_weights={"energy": 1.0},
    )


def test_compute_average_E0s_exact_system():
    # Exactly solvable: E0(H) = -1, E0(O) = -3
    z_table = AtomicNumberTable([1, 8])
    configs = [
        make_config([1, 1], -2.0),  # H2
        make_config([8, 8], -6.0),  # O2
        make_config([1, 1, 8], -5.0),  # H2O
    ]
    e0s = compute_average_E0s(configs, z_table)
    assert set(e0s) == {1, 8}
    assert e0s[1] == pytest.approx(-1.0)
    assert e0s[8] == pytest.approx(-3.0)


def test_compute_average_E0s_least_squares_average():
    # Inconsistent data: lstsq averages. Two H2 molecules at -2 and -4
    # => E0(H) = -1.5 minimizes the squared residual.
    z_table = AtomicNumberTable([1])
    configs = [make_config([1, 1], -2.0), make_config([1, 1], -4.0)]
    e0s = compute_average_E0s(configs, z_table)
    assert e0s[1] == pytest.approx(-1.5)
