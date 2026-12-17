#!/usr/bin/env python3
"""Convert one rMD17 molecule into train/valid/test extended-XYZ files for MACE.

usage:
  python scripts/prepare_rmd17.py --npz data/raw/rmd17/npz_data/rmd17_aspirin.npz \
      --out data/processed/aspirin --seed 0

The tarball from Materials Cloud (see README) also contains official split index files; this
script uses a seeded random split instead so it is easy to vary the seed for ensembles.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmd17_surrogate.data import load_rmd17_npz, make_splits, write_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help="path to rmd17_<molecule>.npz")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=950)
    ap.add_argument("--n-valid", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=1000)
    args = ap.parse_args()

    data = load_rmd17_npz(args.npz)
    n_total = len(data["energies"])
    tr, va, te = make_splits(n_total, args.n_train, args.n_valid, args.n_test, args.seed)

    out = Path(args.out)
    write_split(out / "train.xyz", data, tr)
    write_split(out / "valid.xyz", data, va)
    write_split(out / "test.xyz", data, te)
    print(f"{n_total} configs -> train {len(tr)}, valid {len(va)}, test {len(te)} in {out}")


if __name__ == "__main__":
    main()
