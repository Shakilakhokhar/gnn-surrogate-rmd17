"""Tests for the rMD17 converter using a small synthetic .npz (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ase.io import read  # noqa: E402

from rmd17_surrogate.data import (  # noqa: E402
    ENERGY_KEY,
    FORCES_KEY,
    KCAL_MOL_TO_EV,
    load_rmd17_npz,
    make_splits,
    write_split,
)
from rmd17_surrogate.metrics import mae  # noqa: E402


@pytest.fixture()
def fake_npz(tmp_path):
    rng = np.random.default_rng(0)
    n_conf, n_atoms = 2200, 5
    path = tmp_path / "rmd17_fake.npz"
    np.savez(
        path,
        nuclear_charges=np.array([6, 1, 1, 1, 8]),
        coords=rng.normal(size=(n_conf, n_atoms, 3)),
        energies=rng.normal(size=n_conf) * 10.0,
        forces=rng.normal(size=(n_conf, n_atoms, 3)),
    )
    return path


def test_splits_are_disjoint_and_sized():
    tr, va, te = make_splits(2200, 950, 50, 1000, seed=3)
    assert (len(tr), len(va), len(te)) == (950, 50, 1000)
    assert len(set(tr) | set(va) | set(te)) == 2000


def test_splits_reproducible_and_seed_dependent():
    a = make_splits(2200, seed=1)
    b = make_splits(2200, seed=1)
    c = make_splits(2200, seed=2)
    assert all((x == y).all() for x, y in zip(a, b))
    assert not (a[0] == c[0]).all()


def test_splits_reject_oversized_request():
    with pytest.raises(ValueError):
        make_splits(100, 950, 50, 1000)


def test_unit_conversion_roundtrip(fake_npz, tmp_path):
    data = load_rmd17_npz(fake_npz)
    idx = [4, 17, 99]
    out = tmp_path / "x.xyz"
    write_split(out, data, idx)
    frames = read(out, ":")
    assert len(frames) == 3
    for frame, i in zip(frames, idx):
        assert frame.info[ENERGY_KEY] == pytest.approx(data["energies"][i] * KCAL_MOL_TO_EV, rel=1e-6)
        assert np.allclose(frame.arrays[FORCES_KEY], data["forces"][i] * KCAL_MOL_TO_EV, atol=1e-6)
        assert list(frame.numbers) == [6, 1, 1, 1, 8]


def test_kcal_mol_to_ev_value():
    # 1 kcal/mol = 0.0433641 eV
    assert KCAL_MOL_TO_EV == pytest.approx(0.0433641, rel=1e-4)


def test_mae():
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        mae([1, 2], [1, 2, 3])
