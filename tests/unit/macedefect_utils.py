"""Small, seeded MACEDefect models and periodic structures for the tests."""

import ase
import numpy as np
import torch
from e3nn import o3

from mace import data, modules, tools
from mace.tools import torch_geometric

Z_TABLE = tools.AtomicNumberTable([35, 55, 82])
KNOWN_CHARGES = [-1, 0, 1]
R_MAX = 5.0


def model_config():
    cls = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return dict(
        r_max=R_MAX,
        num_bessel=6,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=cls,
        interaction_cls_first=cls,
        num_interactions=2,
        num_elements=len(Z_TABLE),
        hidden_irreps=o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=o3.Irreps("8x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-1.0, -2.0, -3.0]),
        avg_num_neighbors=12.0,
        atomic_numbers=Z_TABLE.zs,
        correlation=3,
        radial_type="bessel",
        pair_repulsion=True,
        distance_transform="Agnesi",
        atomic_inter_scale=0.5,
        atomic_inter_shift=0.1,
        use_reduced_cg=False,
    )


def build_mace(seed=0):
    torch.manual_seed(seed)
    return modules.ScaleShiftMACE(**model_config())


def build_defect(seed=0, use_qeq=True):
    torch.manual_seed(seed)
    return modules.MACEDefect(
        **model_config(),
        known_charges=KNOWN_CHARGES,
        density_smearing_width=1.2,
        use_qeq=use_qeq,
    )


def set_reference_weights(model):
    """Fill the weights from NumPy, which does not depend on the torch version."""
    rng = np.random.default_rng(2024)
    for _, p in sorted(model.named_parameters()):
        p.data = torch.tensor(rng.normal(0, 1.0, tuple(p.shape)), dtype=p.dtype)
    return model


def structure(repeat=(1, 1, 1), vacancy=False, seed=1):
    """Rattled CsPbBr3 perovskite, optionally with one Br removed."""
    a = 5.6
    atoms = ase.Atoms(
        "CsPbBr3",
        scaled_positions=[
            [0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0],
        ],
        cell=[[a, 0, 0], [0.3, a * 1.02, 0], [0.1, 0.2, a * 0.98]],
        pbc=True,
    ).repeat(repeat)  # fmt: skip
    if vacancy:
        del atoms[4]
    rng = np.random.default_rng(seed)
    atoms.positions += rng.normal(0, 0.08, atoms.positions.shape)
    return atoms


def to_data(atoms, total_charge):
    rng = np.random.default_rng(len(atoms))
    n = len(atoms)
    return data.AtomicData.from_config(
        data.Configuration(
            atomic_numbers=atoms.numbers,
            positions=atoms.positions,
            properties={
                "energy": -2.2 * n,
                "forces": rng.normal(0, 0.3, (n, 3)),
                "charges": rng.normal(0, 0.5, n),
                "total_charge": float(total_charge),
            },
            property_weights={"energy": 1.0, "forces": 1.0, "charges": 1.0},
            cell=np.array(atoms.cell),
            pbc=(True, True, True),
        ),
        z_table=Z_TABLE,
        cutoff=R_MAX,
    )


def make_batch(*pairs):
    """Batch of (atoms, total_charge) pairs."""
    loader = torch_geometric.dataloader.DataLoader(
        [to_data(a, q) for a, q in pairs], batch_size=len(pairs), shuffle=False
    )
    return next(iter(loader))


def default_pairs():
    """Two structures of different size and charge state."""
    return (structure(), 0), (structure((1, 1, 2), vacancy=True, seed=2), 1)


def default_batch():
    return make_batch(*default_pairs())


def run(model, batch, training=False, **kwargs):
    return model(batch.clone().to_dict(), training=training, **kwargs)
