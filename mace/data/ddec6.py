"""Read per-atom DDEC6 charges written by Chargemol (*_net_atomic_charges.xyz)."""

import re
from glob import glob
from typing import List

import ase
import ase.data
import numpy as np

from .utils import Configuration, Configurations

_VECTOR = re.compile(r"\{([^{}]*)\}")


def read_ddec6_charges(
    pattern: str, head_name: str = "Default", charge_tol: float = 0.05
) -> Configurations:
    """
    Read every frame in the file(s) matching `pattern` (a path or glob). A file may
    hold one frame or many concatenated ones; any other text Chargemol appends
    after the atoms is ignored.

    The cell comes from the jmolscript header and the total charge of each frame
    is the sum of its atomic charges, which must be within `charge_tol` of an integer.
    """
    files = sorted(glob(pattern))
    if not files:
        raise FileNotFoundError(f"No DDEC6 charges file matches '{pattern}'")
    configs: List[Configuration] = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        n_before = len(configs)
        i = 0
        while i < len(lines) - 1:
            if not (lines[i].strip().isdigit() and "jmolscript" in lines[i + 1]):
                i += 1
                continue
            n_atoms = int(lines[i])
            where = f"{path}, frame starting at line {i + 1}"
            configs.append(
                _parse_frame(
                    lines[i + 1], lines[i + 2 : i + 2 + n_atoms], n_atoms, where,
                    head_name, charge_tol,
                )
            )  # fmt: skip
            i += 2 + n_atoms
        if len(configs) == n_before:
            raise ValueError(f"No DDEC6 frames (jmolscript header) found in {path}")
    return configs


def _parse_frame(
    header: str,
    rows: List[str],
    n_atoms: int,
    where: str,
    head_name: str,
    charge_tol: float,
) -> Configuration:
    vectors = _VECTOR.findall(header.partition("unitcell")[2])
    if len(vectors) != 3:
        raise ValueError(f"{where}: could not read 3 unitcell vectors from header")
    cell = np.array([[float(x) for x in v.replace(",", " ").split()] for v in vectors])
    try:
        fields = [row.split() for row in rows]
        numbers = np.array([ase.data.atomic_numbers[f[0]] for f in fields])
        values = np.array([[float(x) for x in f[1:5]] for f in fields])
    except (IndexError, KeyError, ValueError) as e:
        raise ValueError(f"{where}: malformed atom line ({e!r})") from e
    if cell.shape != (3, 3) or values.shape != (n_atoms, 4):
        raise ValueError(
            f"{where}: expected a 3x3 cell and {n_atoms} rows of "
            "'element x y z charge'"
        )
    charges = values[:, 3]
    total = float(charges.sum())
    total_charge = round(total)
    if not np.isfinite(values).all() or abs(total - total_charge) > charge_tol:
        raise ValueError(
            f"{where}: charges sum to {total:.4f}, which is not close to an integer"
        )
    return Configuration(
        atomic_numbers=numbers,
        positions=values[:, :3],
        properties={"charges": charges, "total_charge": float(total_charge)},
        property_weights={"energy": 0.0, "forces": 0.0, "charges": 1.0},
        cell=cell,
        pbc=(True, True, True),
        head=head_name,
    )
