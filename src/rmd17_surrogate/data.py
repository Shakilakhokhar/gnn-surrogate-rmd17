"""rMD17 -> extended-XYZ conversion.

rMD17 (Christensen & von Lilienfeld, 2020) ships one .npz per molecule with energies in
kcal/mol, forces in kcal/mol/Angstrom and coordinates in Angstrom. MACE/ASE work in eV and
eV/Angstrom, so everything is converted here, in one place.

IMPORTANT: the rMD17 authors recommend training on at most ~1000 samples because the
structures come from one correlated MD trajectory. Defaults below follow that advice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from ase import Atoms, units
from ase.io import write

# 1 kcal/mol expressed in eV
KCAL_MOL_TO_EV: float = units.kcal / units.mol

# Keys MACE reads by default; we also pass them explicitly in the training scripts.
ENERGY_KEY = "REF_energy"
FORCES_KEY = "REF_forces"


def load_rmd17_npz(path: str | Path) -> Dict[str, np.ndarray]:
    """Load the arrays we need from an rMD17 molecule file (e.g. rmd17_aspirin.npz)."""
    with np.load(path) as d:
        return {k: d[k] for k in ("nuclear_charges", "coords", "energies", "forces")}


def make_splits(
    n_total: int,
    n_train: int = 950,
    n_valid: int = 50,
    n_test: int = 1000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded, disjoint train/valid/test index sets drawn from one random permutation."""
    if n_train + n_valid + n_test > n_total:
        raise ValueError(f"requested {n_train + n_valid + n_test} samples but only {n_total} available")
    perm = np.random.default_rng(seed).permutation(n_total)
    a, b = n_train, n_train + n_valid
    return perm[:a], perm[a:b], perm[b : b + n_test]


def to_atoms(z: np.ndarray, coords: np.ndarray, energy_kcal: float, forces_kcal: np.ndarray) -> Atoms:
    """One configuration as an ASE Atoms object with reference labels in eV and eV/Angstrom."""
    atoms = Atoms(numbers=z, positions=coords)
    atoms.info[ENERGY_KEY] = float(energy_kcal) * KCAL_MOL_TO_EV
    atoms.arrays[FORCES_KEY] = np.asarray(forces_kcal, dtype=float) * KCAL_MOL_TO_EV
    return atoms


def write_split(path: str | Path, data: Dict[str, np.ndarray], idx: Sequence[int]) -> None:
    """Write the selected configurations to an extended-XYZ file."""
    z = data["nuclear_charges"]
    frames = [to_atoms(z, data["coords"][i], data["energies"][i], data["forces"][i]) for i in idx]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write(str(path), frames, format="extxyz")
