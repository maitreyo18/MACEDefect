# MACEDefect (Charge extension to MACE family of MLIPs)

Charge-aware MACE with charge equilibration (QEq) for charged point defects in periodic solids, fused directly into this mace codebase as model type `MACEDefect`.

`E_total = E0 + E_inter + E_QEq` — the total charge `Q` conditions a learned embedding added to every atom's species embedding before message passing, and QEq charges/energy are solved analytically each forward pass.

Everything else (training CLI, `MACECalculator`, cuEquivariance acceleration, checkpoints) works exactly the same way as any other mace model — see the main [README.md](README.md) for those.

## Installation

Use a conda environment with Python 3.11 (tested with 3.11.16):

```bash
module load conda  # on HPC clusters, if conda is not already available
conda create -n mace-defect python=3.11.16
conda activate mace-defect
```

Then install the package:

```bash
pip install -r requirements.txt
git clone https://github.com/maitreyo18/MACEDefect.git
pip install -e .
```

## Usage

### Training

```bash
mace_run_train --config config/scratch_config.yaml
```

`--model MACEDefect` is what selects this architecture; charge states are auto-detected from `total_charge` in the training data, and E0s are computed from neutral (Q=0) structures only.

QEq is on by default. Set `use_qeq: False` in the config (or `--use_qeq False`) to train without it: `E_total = E0 + E_inter`, with the charge embedding kept. The calculator below works the same for every combination of these settings; with `use_qeq: False`, `qeq_energy` is 0 and asking for `qeq_charges` raises an error.

To also train the QEq charges against DDEC6 charges, set (needs `use_qeq: True`):

```yaml
train_charge: True               # default False
charges_file: "ddec6_charges.xyz"  # Chargemol net atomic charges xyz; one or many frames, path or glob
charges_weight: 1.0
charges_batch_size: 2
```

Every training step then adds `charges_weight * mean((q_QEq - q_DDEC6)^2)` over the atoms of a batch from `charges_file` to the energy and force loss. That file is never used for energies or forces. Each frame's total charge is the sum of its DDEC6 charges, rounded to an integer. A `valid_fraction` of the frames is held out, and its charge error is logged each epoch and included in the validation loss.

### Energy & forces

```python
import numpy as np
from mace.calculators import MACECalculator
from ase.io import read, write

atoms = read("structure.vasp", format="vasp")
atoms.info["total_charge"] = -1

calc = MACECalculator(model_paths="checkpoint.model", model_type="MACE-Defect", device="cuda")
atoms.calc = calc

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
interaction_energy = calc.results["interaction_energy"]
qeq_energy = calc.results["qeq_energy"]

# per-atom QEq charges, written alongside the structure
atoms.arrays["charge"] = np.array(calc.results["qeq_charges"]).flatten()
write("structure_charges.xyz", atoms, format="extxyz")
```

### Relaxation

```python
import numpy as np
from ase.optimize import LBFGS
from mace.calculators import MACECalculator
from ase.io import read, write

atoms = read("structure.vasp", format="vasp")
atoms.info["total_charge"] = -1

calc = MACECalculator(model_paths="checkpoint.model", model_type="MACE-Defect", device="cuda")
atoms.calc = calc

opt = LBFGS(atoms, logfile="relax.log")
opt.run(fmax=0.01)

print(f"Relaxed energy: {atoms.get_potential_energy():.4f} eV")

# per-atom QEq charges, written alongside the relaxed structure
atoms.arrays["charge"] = np.array(calc.results["qeq_charges"]).flatten()
write("relaxed_charges.xyz", atoms, format="extxyz")
```
