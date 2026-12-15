"""The core MACE and QEq algorithms must not change when features are added.

* MACE: MACEDefect's interaction energy is compared with plain ScaleShiftMACE.
* QEq: charges and energy are compared with an independent NumPy solution.
"""

import ase
import numpy as np
import pytest
import torch

from mace import data
from mace.calculators import MACECalculator
from mace.cli.convert_cueq_e3nn import run as run_cueq_to_e3nn
from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq
from tests.helpers import CUDA_AVAILABLE
from tests.unit.macedefect_utils import (
    Z_TABLE,
    build_defect,
    build_mace,
    default_batch,
    default_pairs,
    make_batch,
    run,
    set_reference_weights,
    structure,
)

pytestmark = pytest.mark.polar  # QEq needs graph_longrange


@pytest.fixture(autouse=True)
def _float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def assert_close(a, b, atol=1e-9, rtol=1e-9):
    torch.testing.assert_close(
        torch.as_tensor(a), torch.as_tensor(b), atol=atol, rtol=rtol
    )


# ---------------------------------------------------------------------------
# Core MACE
# ---------------------------------------------------------------------------

# Frozen outputs. If a PR changes these numbers, it changed the core algorithm:
# update them only when that is the purpose of the PR. Forces are of atoms 0, 3, 9.
FROZEN_MACE = {
    "energy": [-7.82232460373, -14.6221755262],
    "forces": [
        [0.000236471277857, 0.00213064743741, -0.000340931303053],
        [-0.00255662010723, 0.00270478170347, -0.00119647510055],
        [-4.55139978241e-05, -0.00172106735916, 0.000522319741909],
    ],
}
FROZEN_DEFECT = {
    "energy": [-8.24142860163, -14.2150446241],
    "forces": [
        [-0.0222098706758, 0.0140287331138, -0.00630233259224],
        [-0.0431262948885, -0.0131888234217, -0.0108591775775],
        [0.00309758743013, -0.00623708121604, 0.00158495685897],
    ],
    "qeq_charges": [0.73951556876, -0.647556633887, -0.285218325775],
}


@pytest.mark.parametrize(
    "build, frozen",
    [(build_mace, FROZEN_MACE), (build_defect, FROZEN_DEFECT)],
    ids=["MACE", "MACEDefect"],
)
def test_outputs_are_unchanged(build, frozen):
    out = run(set_reference_weights(build()), default_batch())
    for key, expected in frozen.items():
        actual = out[key] if key == "energy" else out[key][[0, 3, 9]]
        assert_close(actual.detach(), expected, atol=1e-8, rtol=1e-8)


@pytest.fixture(name="mace_and_defect", params=[True, False], ids=["qeq", "no_qeq"])
def _mace_and_defect(request):
    """ScaleShiftMACE and a MACEDefect with the same weights and no charge embedding."""
    mace = build_mace(seed=0)
    defect = build_defect(seed=1, use_qeq=request.param)
    result = defect.load_state_dict(mace.state_dict(), strict=False)
    assert not result.unexpected_keys
    torch.nn.init.zeros_(defect.charge_embedding.weight)
    return mace, defect


def test_interaction_energy_is_plain_mace(mace_and_defect):
    mace, defect = mace_and_defect
    batch = default_batch()
    ref, out = run(mace, batch), run(defect, batch)
    assert_close(out["interaction_energy"], ref["interaction_energy"])
    assert_close(out["node_feats"], ref["node_feats"])
    # E_total = E0 + E_inter + E_QEq
    assert_close(out["energy"], ref["energy"] + out["qeq_energy"])


def test_no_qeq_forces_are_plain_mace():
    mace, defect = build_mace(seed=0), build_defect(seed=1, use_qeq=False)
    defect.load_state_dict(mace.state_dict(), strict=False)
    torch.nn.init.zeros_(defect.charge_embedding.weight)
    batch = default_batch()
    assert_close(run(defect, batch)["forces"], run(mace, batch)["forces"])


def test_e0_is_sum_of_atomic_energies():
    out = run(build_defect(), default_batch())
    e0 = out["energy"] - out["interaction_energy"] - out["qeq_energy"]
    # Cs + Pb + 3 Br, and Cs2Pb2Br5; E0(Br, Cs, Pb) = -1, -2, -3
    assert_close(e0, torch.tensor([-8.0, -15.0]))


def test_charge_state_conditions_the_model():
    model, atoms = build_defect(), structure()
    e_inter = [
        run(model, make_batch((atoms, q)))["interaction_energy"].item()
        for q in (-1, 0, 1)
    ]
    assert len({round(e, 8) for e in e_inter}) == 3


def test_unseen_charge_state_raises():
    with pytest.raises(Exception, match="Unseen charge state"):
        run(build_defect(), make_batch((structure(), 3)))


@pytest.mark.parametrize("use_qeq", [True, False])
def test_rotation_equivariance(use_qeq):
    model, atoms = build_defect(use_qeq=use_qeq), structure()
    rot = ase.Atoms(cell=np.eye(3))
    rot.rotate(50, (1, 2, 3), rotate_cell=True)
    R = np.array(rot.cell)  # row vectors: x_rotated = x @ R
    rotated = atoms.copy()
    rotated.set_cell(atoms.cell.array @ R)
    rotated.positions = atoms.positions @ R

    a = run(model, make_batch((atoms, 1)))
    b = run(model, make_batch((rotated, 1)))
    assert_close(a["energy"], b["energy"])
    assert_close(a["forces"] @ torch.tensor(R), b["forces"], atol=1e-8)
    if use_qeq:
        assert_close(a["qeq_charges"], b["qeq_charges"])


def test_translation_permutation_and_periodic_images():
    model, atoms = build_defect(), structure((1, 1, 2), vacancy=True)
    ref = run(model, make_batch((atoms, 1)))
    perm = np.random.default_rng(0).permutation(len(atoms))
    moved = atoms[perm]
    moved.positions += [0.7, -0.4, 1.1]
    moved.positions[0] += atoms.cell.array[0] - atoms.cell.array[2]
    out = run(model, make_batch((moved, 1)))
    assert_close(out["energy"], ref["energy"])
    assert_close(out["forces"], ref["forces"][perm], atol=1e-8)
    assert_close(out["qeq_charges"], ref["qeq_charges"][perm])


def test_batching_does_not_mix_graphs():
    model, pairs = build_defect(), default_pairs()
    together = run(model, make_batch(*pairs))
    apart = [run(model, make_batch(p)) for p in pairs]
    for key in ("energy", "qeq_energy", "qeq_charges", "forces"):
        assert_close(together[key], torch.cat([o[key] for o in apart]), atol=1e-8)


@pytest.mark.cueq
def test_cueq_matches_e3nn():
    """Training on a GPU runs the cuEquivariance version of the model."""
    device = "cuda" if CUDA_AVAILABLE else "cpu"
    model = build_defect().to(device)
    batch = default_batch().to(device)
    cueq = run_e3nn_to_cueq(model, device=device)
    back = run_cueq_to_e3nn(cueq, device=device).to(device)
    out = run(model, batch)
    for other in (run(cueq, batch), run(back, batch)):
        for key in ("energy", "forces", "qeq_charges", "qeq_energy"):
            assert_close(other[key], out[key], atol=1e-8, rtol=1e-8)


# ---------------------------------------------------------------------------
# QEq
# ---------------------------------------------------------------------------


def coulomb_matrix(atoms, sigma, kcut):
    """J_ij = (1 / eps0 V) * sum_{0 < |k| <= kcut} exp(-(sigma k)^2) / k^2 cos(k.r_ij)"""
    # pylint: disable-next=import-outside-toplevel
    from graph_longrange.utils import FIELD_CONSTANT

    n = np.arange(-12, 13)
    grid = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    k = grid @ (2 * np.pi * np.linalg.inv(atoms.cell.array).T)
    k2 = (k**2).sum(1)
    keep = (k2 > 1e-12) & (k2 <= kcut**2)
    k, k2 = k[keep], k2[keep]
    weight = np.exp(-(sigma**2) * k2) / k2
    phase = np.exp(1j * k @ atoms.positions.T)
    J = np.einsum("k,ki,kj->ij", weight, phase, phase.conj()).real
    return FIELD_CONSTANT / atoms.get_volume() * J


def test_qeq_matches_independent_solution():
    model, pairs = build_defect(), default_pairs()
    batch = make_batch(*pairs)
    out = run(model, batch)
    for g, (atoms, total_charge) in enumerate(pairs):
        sel = (batch.batch == g).numpy()
        chi = out["chi"].detach().numpy()[sel]
        eta = out["eta"].detach().numpy()[sel]
        n = len(atoms)
        J = coulomb_matrix(atoms, model.density_smearing_width, model.kspace_cutoff)

        # minimise E(q) = chi.q + q.diag(eta).q/2 + q.J.q/2 with sum(q) = Q
        lhs = np.zeros((n + 1, n + 1))
        lhs[:n, :n] = J + np.diag(eta + 1e-6)
        lhs[:n, n] = lhs[n, :n] = 1.0
        q = np.linalg.solve(lhs, np.append(-chi, total_charge))[:n]
        energy = chi @ q + 0.5 * (eta * q**2).sum() + 0.5 * q @ J @ q

        assert_close(out["qeq_charges"].detach()[sel], q, atol=1e-8)
        assert_close(out["qeq_energy"].detach()[g], energy, atol=1e-8)


def test_qeq_conserves_total_charge_and_hardness_is_positive():
    batch = make_batch(*[(structure(seed=s), q) for s, q in ((1, -1), (2, 0), (3, 1))])
    out = run(build_defect(), batch)
    totals = torch.zeros(3).index_add(0, batch.batch, out["qeq_charges"].detach())
    assert_close(totals, torch.tensor([-1.0, 0.0, 1.0]), atol=1e-10)
    assert (out["eta"] > 0).all()


def test_qeq_forces_match_finite_differences():
    """Isolates E_QEq's share of the forces, including dq/dr through the solve."""
    model, atoms = build_defect(), structure()
    h = 1e-4
    batch = make_batch((atoms, 1)).to_dict()
    e_qeq = model(batch, training=True)["qeq_energy"].sum()
    forces = -torch.autograd.grad(e_qeq, batch["positions"])[0]
    for i, c in ((0, 0), (1, 2), (3, 1)):
        e = []
        for sign in (1, -1):
            moved = atoms.copy()
            moved.positions[i, c] += sign * h
            e.append(run(model, make_batch((moved, 1)))["qeq_energy"].item())
        assert forces[i, c].item() == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=1e-6)


def _stress_and_finite_difference(use_qeq):
    model, atoms = build_defect(use_qeq=use_qeq), structure()
    out = run(model, make_batch((atoms, 1)), compute_stress=True)
    h, fd = 1e-5, np.zeros(3)
    for i in range(3):
        e = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[i, i] += sign * h
            strained = atoms.copy()
            strained.set_cell(atoms.cell.array @ strain, scale_atoms=True)
            e.append(run(model, make_batch((strained, 1)))["energy"].item())
        fd[i] = (e[0] - e[1]) / (2 * h) / atoms.get_volume()
    return out["stress"][0].detach().numpy().diagonal(), fd


def test_stress_without_qeq_matches_finite_differences():
    stress, fd = _stress_and_finite_difference(use_qeq=False)
    np.testing.assert_allclose(stress, fd, atol=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: QEq uses the unstrained cell, so its stress is incomplete. "
    "Energies and forces are right; do not relax cells with a QEq model.",
)
def test_stress_with_qeq_matches_finite_differences():
    stress, fd = _stress_and_finite_difference(use_qeq=True)
    np.testing.assert_allclose(stress, fd, atol=1e-6)


# ---------------------------------------------------------------------------
# Additions on top of the core
# ---------------------------------------------------------------------------


def test_use_qeq_false_removes_only_qeq():
    model = build_defect(use_qeq=False)
    names = {n for n, _ in model.named_parameters()}
    assert not any("chi_readouts" in n or "eta_readouts" in n for n in names)
    assert "charge_embedding.weight" in names
    out = run(model, default_batch())
    assert out["qeq_charges"] is None
    assert_close(out["qeq_energy"], torch.zeros(2))


@pytest.mark.parametrize("use_qeq", [True, False])
def test_calculator_matches_model(tmp_path, use_qeq):
    model, atoms = build_defect(use_qeq=use_qeq), structure()
    path = tmp_path / "defect.model"
    torch.save(model, path)
    out = run(model, make_batch((atoms, -1)))
    atoms.info["total_charge"] = -1
    atoms.calc = MACECalculator(
        model_paths=str(path), model_type="MACE-Defect", device="cpu"
    )
    assert atoms.get_potential_energy() == pytest.approx(out["energy"].item())
    assert_close(atoms.get_forces(), out["forces"].detach(), atol=1e-8)
    if use_qeq:
        charges = np.array(atoms.calc.results["qeq_charges"]).flatten()
        assert_close(charges, out["qeq_charges"].detach())
    else:
        with pytest.raises(Exception, match="use_qeq=False"):
            atoms.calc.results["qeq_charges"]  # pylint: disable=pointless-statement


def _ddec6_frame(atoms, charges):
    cell = ", ".join(
        "{" + ", ".join(f"{x:.8f}" for x in row) + "}" for row in atoms.cell.array
    )
    rows = [
        f"{s} {x:.8f} {y:.8f} {z:.8f} {q:.8f}"
        for s, (x, y, z), q in zip(
            atoms.get_chemical_symbols(), atoms.positions, charges
        )
    ]
    header = f'jmolscript: load "" {{1 1 1}} spacegroup "x,y,z" unitcell [ {cell} ]'
    return "\n".join([str(len(atoms)), header, *rows, "", "other Chargemol text", ""])


def test_read_ddec6_charges(tmp_path):
    a, b = structure(), structure((1, 1, 2), vacancy=True)
    q_a = np.array([0.9, 1.0, -0.7, -0.6, -0.6])  # sums to 0
    q_b = np.full(len(b), 1.01 / len(b))  # sums to 1.01 -> Q = 1
    path = tmp_path / "charges.xyz"
    path.write_text(_ddec6_frame(a, q_a) + _ddec6_frame(b, q_b))
    configs = data.read_ddec6_charges(str(path))
    assert [c.properties["total_charge"] for c in configs] == [0.0, 1.0]
    for config, atoms, q in zip(configs, (a, b), (q_a, q_b)):
        np.testing.assert_allclose(config.positions, atoms.positions, atol=1e-7)
        np.testing.assert_allclose(config.cell, atoms.cell.array, atol=1e-7)
        np.testing.assert_allclose(config.properties["charges"], q, atol=1e-7)
        assert set(config.atomic_numbers) <= set(Z_TABLE.zs)

    path.write_text(_ddec6_frame(a, q_a + 0.1))
    with pytest.raises(ValueError, match="not close to an integer"):
        data.read_ddec6_charges(str(path))
