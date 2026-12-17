#!/usr/bin/env python3
"""Evaluate one or more trained MACE models on a test .xyz file.

usage:
  python scripts/evaluate.py --models results/models/mace_aspirin_seed0.model \
         --test data/processed/aspirin/test.xyz --device cuda

Reports MAE for total energy (meV), energy per atom (meV/atom) and forces (meV/Angstrom).
With several models it also reports the ensemble-mean error.

NOT YET RUN by the author of this skeleton (needs a trained model and mace-torch installed).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rmd17_surrogate.data import ENERGY_KEY, FORCES_KEY  # noqa: E402
from rmd17_surrogate.metrics import mae  # noqa: E402


def predict(model_path: str, frames, device: str):
    from mace.calculators import MACECalculator  # imported lazily so tests do not need MACE

    calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float64")
    energies, forces = [], []
    for atoms in frames:
        a = atoms.copy()
        a.calc = calc
        energies.append(a.get_potential_energy())
        forces.append(a.get_forces())
    return np.array(energies), np.array(forces)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    frames = read(args.test, ":")
    n_atoms = len(frames[0])
    e_ref = np.array([f.info[ENERGY_KEY] for f in frames])
    f_ref = np.array([f.arrays[FORCES_KEY] for f in frames])

    all_e, all_f = [], []
    for m in args.models:
        e, f = predict(m, frames, args.device)
        all_e.append(e)
        all_f.append(f)
        print(
            f"{Path(m).name}: E MAE {1000 * mae(e, e_ref):.2f} meV "
            f"({1000 * mae(e, e_ref) / n_atoms:.2f} meV/atom), F MAE {1000 * mae(f, f_ref):.2f} meV/A"
        )

    if len(args.models) > 1:
        e_m, f_m = np.mean(all_e, axis=0), np.mean(all_f, axis=0)
        print(
            f"ensemble mean ({len(args.models)} models): E MAE {1000 * mae(e_m, e_ref):.2f} meV, "
            f"F MAE {1000 * mae(f_m, f_ref):.2f} meV/A"
        )


if __name__ == "__main__":
    main()
