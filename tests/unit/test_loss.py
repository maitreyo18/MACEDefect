"""Unit tests for mace/modules/loss.py.

Every expected value is computed BY HAND in the test (concrete numbers for
tiny batches), never by re-applying the module's formula. The canonical
batch is a single config with 2 atoms; multi-config cases use 2 configs.

The loss functions only touch a handful of Batch fields (via attribute or
item access): energy, forces, stress, virials, dipole, polarizability, ptr,
weight, energy_weight, forces_weight, stress_weight, virials_weight. A
minimal stand-in object providing both access styles is enough.
"""

import pytest
import torch

from mace.modules.loss import (
    WeightedEnergyForcesLoss,
    mean_squared_error_energy,
    mean_squared_error_forces,
    reduce_loss,
    weighted_mean_squared_error_energy,
)


class FakeBatch:
    """Minimal stand-in for torch_geometric.Batch: the loss functions use
    both attribute access (ref.ptr, ref.weight) and item access
    (ref["energy"])."""

    def __init__(self, **fields):
        self._fields = dict(fields)

    def __getattr__(self, name):
        try:
            return self._fields[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __getitem__(self, key):
        return self._fields[key]


def make_ref(num_atoms_per_graph=(2,), **overrides):
    """Build a reference batch of len(num_atoms_per_graph) configs with all
    fields zeroed / weights 1, then apply overrides."""
    n_graphs = len(num_atoms_per_graph)
    ptr = [0]
    for n in num_atoms_per_graph:
        ptr.append(ptr[-1] + n)
    total_atoms = ptr[-1]
    fields = {
        "ptr": torch.tensor(ptr, dtype=torch.long),
        "weight": torch.ones(n_graphs),
        "energy_weight": torch.ones(n_graphs),
        "forces_weight": torch.ones(n_graphs),
        "stress_weight": torch.ones(n_graphs),
        "virials_weight": torch.ones(n_graphs),
        "energy": torch.zeros(n_graphs),
        "forces": torch.zeros(total_atoms, 3),
        "stress": torch.zeros(n_graphs, 3, 3),
        "virials": torch.zeros(n_graphs, 3, 3),
        "dipole": torch.zeros(n_graphs, 3),
        "polarizability": torch.zeros(n_graphs, 3, 3),
    }
    fields.update(overrides)
    return FakeBatch(**fields)


def clone_pred(ref):
    """Prediction dict identical to the reference (loss must be 0)."""
    keys = ("energy", "forces", "stress", "virials", "dipole", "polarizability")
    return {k: ref[k].clone() for k in keys}


# ---------------------------------------------------------------------------
# reduce_loss
# ---------------------------------------------------------------------------


def test_reduce_loss_is_plain_mean_without_ddp():
    raw = torch.tensor([1.0, 2.0, 3.0])
    assert reduce_loss(raw, ddp=False).item() == pytest.approx(2.0)
    # ddp=None with torch.distributed not initialized also means plain mean
    assert reduce_loss(raw, ddp=None).item() == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# elementary loss functions
# ---------------------------------------------------------------------------


def test_mean_squared_error_energy():
    ref = make_ref(energy=torch.tensor([10.0]))
    pred = clone_pred(ref)
    assert mean_squared_error_energy(ref, pred).item() == pytest.approx(0.0)

    # 1 config: (10 - 13)^2 = 9 (no per-atom normalization in this variant)
    pred["energy"] = torch.tensor([13.0])
    assert mean_squared_error_energy(ref, pred).item() == pytest.approx(9.0)


def test_weighted_mean_squared_error_energy_per_atom_normalization():
    # 1 config, 2 atoms, energy deviation 2.0 -> ((2)/2)^2 = 1.0
    ref = make_ref(num_atoms_per_graph=(2,), energy=torch.tensor([10.0]))
    pred = clone_pred(ref)
    pred["energy"] = torch.tensor([12.0])
    assert weighted_mean_squared_error_energy(ref, pred).item() == pytest.approx(1.0)


def test_weighted_mean_squared_error_energy_config_weights():
    # 2 configs of 2 atoms, both with per-atom deviation 1.0 (raw = 1 each),
    # config weights [1, 3] -> raw = [1, 3] -> mean = 2
    ref = make_ref(
        num_atoms_per_graph=(2, 2),
        energy=torch.tensor([0.0, 0.0]),
        weight=torch.tensor([1.0, 3.0]),
    )
    pred = clone_pred(ref)
    pred["energy"] = torch.tensor([2.0, 2.0])
    assert weighted_mean_squared_error_energy(ref, pred).item() == pytest.approx(2.0)

    # per-config energy_weight scales the same way: [2, 2] doubles everything
    ref2 = make_ref(
        num_atoms_per_graph=(2, 2),
        energy=torch.tensor([0.0, 0.0]),
        weight=torch.tensor([1.0, 3.0]),
        energy_weight=torch.tensor([2.0, 2.0]),
    )
    assert weighted_mean_squared_error_energy(ref2, pred).item() == pytest.approx(4.0)


def test_mean_squared_error_forces():
    # 1 config, 2 atoms; deviation 1.0 in a single component:
    # squared errors = [1, 0, 0, 0, 0, 0] -> mean over 6 elements = 1/6
    ref = make_ref(num_atoms_per_graph=(2,))
    pred = clone_pred(ref)
    assert mean_squared_error_forces(ref, pred).item() == pytest.approx(0.0)

    pred["forces"] = torch.zeros(2, 3)
    pred["forces"][0, 0] = 1.0
    assert mean_squared_error_forces(ref, pred).item() == pytest.approx(1.0 / 6.0)

    # config weight 3 multiplies every per-atom contribution -> 3/6
    ref_w = make_ref(num_atoms_per_graph=(2,), weight=torch.tensor([3.0]))
    assert mean_squared_error_forces(ref_w, pred).item() == pytest.approx(3.0 / 6.0)

    # per-config forces_weight acts identically -> 3/6
    ref_fw = make_ref(num_atoms_per_graph=(2,), forces_weight=torch.tensor([3.0]))
    assert mean_squared_error_forces(ref_fw, pred).item() == pytest.approx(3.0 / 6.0)


# ---------------------------------------------------------------------------
# WeightedEnergyForcesLoss
# ---------------------------------------------------------------------------


def test_weighted_energy_forces_loss_zero():
    ref = make_ref(energy=torch.tensor([-7.5]))
    pred = clone_pred(ref)
    loss = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
    assert loss(ref, pred).item() == pytest.approx(0.0)


def test_weighted_energy_forces_loss_hand_value():
    # energy: dev 2.0 over 2 atoms -> 1.0; forces: dev 1.0 in one of 6 -> 1/6
    ref = make_ref(num_atoms_per_graph=(2,), energy=torch.tensor([10.0]))
    pred = clone_pred(ref)
    pred["energy"] = torch.tensor([12.0])
    pred["forces"][0, 0] = 1.0
    loss = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
    assert loss(ref, pred).item() == pytest.approx(1.0 + 1.0 / 6.0)


def test_weighted_energy_forces_loss_global_weights_scale():
    ref = make_ref(num_atoms_per_graph=(2,), energy=torch.tensor([10.0]))
    pred = clone_pred(ref)
    pred["energy"] = torch.tensor([12.0])
    pred["forces"][0, 0] = 1.0
    loss = WeightedEnergyForcesLoss(energy_weight=2.0, forces_weight=12.0)
    # 2 * 1.0 + 12 * (1/6) = 4.0
    assert loss(ref, pred).item() == pytest.approx(4.0)


def test_weighted_energy_forces_loss_config_weight_scales_both_terms():
    ref = make_ref(
        num_atoms_per_graph=(2,),
        energy=torch.tensor([10.0]),
        weight=torch.tensor([3.0]),
    )
    pred = clone_pred(ref)
    pred["energy"] = torch.tensor([12.0])
    pred["forces"][0, 0] = 1.0
    loss = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
    # 3 * 1.0 + 3 * (1/6) = 3.5
    assert loss(ref, pred).item() == pytest.approx(3.5)
