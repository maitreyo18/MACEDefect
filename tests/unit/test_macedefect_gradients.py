"""Gradients must reach every MACEDefect parameter, and they must be right.

Each analytic gradient is checked against a finite difference. The force loss
also exercises the double backward pass through MACE and the QEq solve.
"""

import numpy as np
import pytest
import torch

from mace import modules
from mace.tools import torch_geometric
from mace.tools.train import (
    ChargeTraining,
    charge_loss,
    evaluate,
    evaluate_charges,
    take_step,
    train_one_epoch,
)
from tests.unit.macedefect_utils import (
    KNOWN_CHARGES,
    Z_TABLE,
    build_defect,
    default_batch,
    default_pairs,
    make_batch,
    run,
    structure,
    to_data,
)

pytestmark = pytest.mark.polar  # QEq needs graph_longrange

LOSS_FN = modules.WeightedEnergyForcesLoss(energy_weight=30.0, forces_weight=50.0)
OUTPUT_ARGS = {"forces": True, "virials": False, "stress": False}


@pytest.fixture(autouse=True)
def _float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def energy_loss(model, batch):
    out = run(model, batch, training=True, compute_force=False)
    return torch.square(out["energy"] - batch.energy).mean()


def forces_loss(model, batch):
    out = run(model, batch, training=True)
    return torch.square(out["forces"] - batch.forces).mean()


def training_loss(model, batch):
    return LOSS_FN(pred=run(model, batch, training=True), ref=batch)


def charges_loss(model, batch):
    return charge_loss(model, batch.clone(), training=True).mean()


LOSSES = {
    "energy": energy_loss,
    "forces": forces_loss,
    "energy+forces": training_loss,
    "charges": charges_loss,
}


def gradients(model, *losses_and_batches):
    """Gradients of the summed losses, by parameter name."""
    model.zero_grad(set_to_none=True)
    for loss, batch in losses_and_batches:
        loss(model, batch).backward()
    return {
        n: torch.zeros_like(p) if p.grad is None else p.grad.clone()
        for n, p in model.named_parameters()
    }


def unreachable(loss_name, name):
    """The energy readouts do not affect the QEq charges; everything else does."""
    return loss_name == "charges" and name.startswith("readouts.")


@pytest.mark.parametrize("use_qeq", [True, False], ids=["qeq", "no_qeq"])
@pytest.mark.parametrize("loss_name", LOSSES)
def test_gradient_reaches_every_parameter(loss_name, use_qeq):
    if loss_name == "charges" and not use_qeq:
        pytest.skip("no charges without QEq")
    model = build_defect(use_qeq=use_qeq)
    grads = gradients(model, (LOSSES[loss_name], default_batch()))
    assert all(torch.isfinite(g).all() for g in grads.values())
    dead = {n for n, g in grads.items() if g.norm() < 1e-12}
    assert dead == {n for n in grads if unreachable(loss_name, n)}


@pytest.mark.parametrize("use_qeq", [True, False], ids=["qeq", "no_qeq"])
@pytest.mark.parametrize("loss_name", LOSSES)
def test_gradients_match_finite_differences(loss_name, use_qeq):
    """Directional derivative along a random direction in each parameter."""
    if loss_name == "charges" and not use_qeq:
        pytest.skip("no charges without QEq")
    model, batch = build_defect(use_qeq=use_qeq), default_batch()
    loss = LOSSES[loss_name]
    grads = gradients(model, (loss, batch))
    scale = max(g.norm().item() for g in grads.values())
    generator = torch.Generator().manual_seed(0)
    h = 1e-5
    for name, p in model.named_parameters():
        d = torch.randn(p.shape, generator=generator)
        d /= d.norm()
        value = p.detach().clone()
        ends = []
        for sign in (1, -1):
            p.data = value + sign * h * d
            ends.append(loss(model, batch).item())
        p.data = value
        numeric = (ends[0] - ends[1]) / (2 * h)
        analytic = (grads[name] * d).sum().item()
        assert analytic == pytest.approx(numeric, rel=1e-4, abs=1e-6 * scale), name


@pytest.mark.parametrize("use_qeq", [True, False], ids=["qeq", "no_qeq"])
@pytest.mark.parametrize("total_charge", KNOWN_CHARGES)
def test_forces_match_finite_differences(total_charge, use_qeq):
    model, atoms = build_defect(use_qeq=use_qeq), structure()
    forces = run(model, make_batch((atoms, total_charge)))["forces"]
    assert forces.sum(0).abs().max() < 1e-8
    h = 1e-4
    numeric = np.zeros((len(atoms), 3))
    for i, c in np.ndindex(numeric.shape):
        e = []
        for sign in (1, -1):
            moved = atoms.copy()
            moved.positions[i, c] += sign * h
            e.append(run(model, make_batch((moved, total_charge)))["energy"].item())
        numeric[i, c] = -(e[0] - e[1]) / (2 * h)
    np.testing.assert_allclose(forces.detach().numpy(), numeric, atol=1e-6)


def test_charge_embedding_rows_train_independently():
    """Only the charge states in the batch get a gradient."""
    model = build_defect()
    grads = gradients(model, (training_loss, default_batch()))  # Q = 0 and 1
    norms = grads["charge_embedding.weight"].norm(dim=-1)
    seen = torch.tensor([q in (0, 1) for q in model.known_charges.tolist()])
    assert (norms[seen] > 1e-12).all()
    assert (norms[~seen] == 0).all()


def test_position_gradient_flows_through_qeq_charges():
    """dq/dr is nonzero, so charges respond to the structure."""
    batch = default_batch().to_dict()
    out = build_defect()(batch, training=True)
    (grad,) = torch.autograd.grad(out["qeq_charges"][0], batch["positions"])
    assert torch.isfinite(grad).all() and grad.norm() > 1e-8


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _step(model, batch, max_grad_norm=None, lr=1e-3, **kwargs):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    return take_step(
        model=model,
        loss_fn=LOSS_FN,
        batch=batch.clone(),
        optimizer=optimizer,
        ema=None,
        output_args=OUTPUT_ARGS,
        max_grad_norm=max_grad_norm,
        device=torch.device("cpu"),
        **kwargs,
    )


@pytest.mark.parametrize("with_charges", [False, True])
def test_take_step_applies_the_full_gradient(with_charges):
    model, batch = build_defect(), default_batch()
    charge_batch = make_batch((structure(seed=5), -1))
    weight, lr = 0.7, 1e-3
    terms, kwargs = [(training_loss, batch)], {}
    if with_charges:
        terms.append((lambda m, b: weight * charges_loss(m, b), charge_batch))
        kwargs = dict(charge_batch=charge_batch.clone(), charges_weight=weight)
    expected = gradients(model, *terms)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    _step(model, batch, lr=lr, **kwargs)
    for n, p in model.named_parameters():
        torch.testing.assert_close(
            p.detach(), before[n] - lr * expected[n], atol=1e-10, rtol=1e-8
        )


def test_gradient_clipping_limits_the_step():
    model, batch = build_defect(), default_batch()
    grads = gradients(model, (training_loss, batch))
    assert sum(g.norm() ** 2 for g in grads.values()) ** 0.5 > 0.1
    before = [p.detach().clone() for p in model.parameters()]
    _step(model, batch, max_grad_norm=0.1, lr=1.0)
    step = sum((p - b).norm() ** 2 for p, b in zip(model.parameters(), before)) ** 0.5
    assert step.item() == pytest.approx(0.1, rel=1e-4)


class _Logger:
    def __init__(self):
        self.entries = []

    def log(self, entry):
        self.entries.append(dict(entry))


@pytest.mark.parametrize("mode", ["qeq", "no_qeq", "charges"])
def test_training_reduces_the_loss(mode):
    model = build_defect(use_qeq=mode != "no_qeq")
    dataset = [to_data(a, q) for a, q in default_pairs()]
    loader = torch_geometric.dataloader.DataLoader(dataset, batch_size=2)
    charges = charge_batches = None
    if mode == "charges":
        charges = ChargeTraining(train_loader=loader, valid_loader=loader, weight=10.0)
        charge_batches = iter(list(loader) * 40)
        q_before, _ = evaluate_charges(model, loader, torch.device("cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    logger = _Logger()
    for epoch in range(25):
        train_one_epoch(
            model=model,
            loss_fn=LOSS_FN,
            data_loader=loader,
            optimizer=optimizer,
            epoch=epoch,
            output_args=OUTPUT_ARGS,
            max_grad_norm=10.0,
            ema=None,
            logger=logger,
            device=torch.device("cpu"),
            distributed=False,
            charge_batches=charge_batches,
            charges_weight=charges.weight if charges else 0.0,
        )
    losses = [float(e["loss"]) for e in logger.entries]
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.8 * losses[0]
    if mode == "charges":
        q_after, per_element = evaluate_charges(model, loader, torch.device("cpu"))
        assert q_after < q_before
        assert set(per_element) == set(Z_TABLE.zs)


def test_evaluation_leaves_parameters_trainable():
    model = build_defect()
    loader = torch_geometric.dataloader.DataLoader([to_data(*default_pairs()[0])])
    evaluate(model, LOSS_FN, loader, OUTPUT_ARGS, torch.device("cpu"))
    evaluate_charges(model, loader, torch.device("cpu"))
    assert all(p.requires_grad and p.grad is None for p in model.parameters())
