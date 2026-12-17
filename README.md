# gnn-surrogate-rmd17

An equivariant graph neural network (MACE) as a surrogate for DFT energies and forces on the
revised MD17 benchmark, with an accuracy table, a small-ensemble uncertainty study and a
multi-GPU data-parallel scaling study.

> Inspired by CASUS's MALA (ML surrogates of density functional theory). This is an independent
> student project, not affiliated with HZDR/CASUS. It does not use MALA itself.

## Headline results
_TODO: fill after training._

| Molecule | Train size | Energy MAE (meV) | Force MAE (meV/Å) | Seeds |
|---|---|---|---|---|
| aspirin | 950 | _tbd_ | _tbd_ | 3 |

| GPUs | s/epoch | Speed-up | Efficiency |
|---|---|---|---|
| 1 | _tbd_ | 1.0 | 1.0 |
| 2 | _tbd_ | _tbd_ | _tbd_ |

## Important dataset note
rMD17's authors advise **not training on more than ~1000 samples**: the structures come from one
correlated MD trajectory. Accuracy results here therefore use a 950/50 train/valid split and a
disjoint 1000-sample test set. rMD17 is too small for a meaningful scaling study; see
`scripts/train_ddp.sh` for how scaling is handled.

## Status
- [x] Converter rMD17 -> extended XYZ in eV and eV/Å, seeded disjoint splits, unit tests
- [x] Training scripts (single GPU, torchrun) written -- **not yet run**
- [x] Evaluation script written -- **not yet run**
- [ ] Accuracy table, 3 seeds
- [ ] Scaling table / plot
- [ ] Ensemble uncertainty (stub)

## Quick start
```bash
# 1. PyTorch for your CUDA version first (https://pytorch.org), then
pip install -r requirements.txt
pytest -q

# 2. Data: rMD17 is a ~1 GB CC0 tarball, https://archive.materialscloud.org/record/466
tar xjf rmd17.tar.bz2 -C data/raw
python scripts/prepare_rmd17.py --npz data/raw/rmd17/npz_data/rmd17_aspirin.npz --out data/processed/aspirin

# 3. Train (GPU) and evaluate
MOL=aspirin SEED=0 ./scripts/train_mace.sh
python scripts/evaluate.py --models results/models/mace_aspirin_seed0.model --test data/processed/aspirin/test.xyz --device cuda
```
Free GPUs: see `notebooks/kaggle_runner.md` (Kaggle offers T4 x2).

## Layout
```
src/rmd17_surrogate/     data conversion (units!), splits, metrics
scripts/                 prepare, train (1 GPU / DDP), evaluate, ensemble + scaling stubs
configs/                 reserved for run configs
tests/                   pytest with a synthetic dataset (no download needed)
notebooks/               Kaggle runner
docs/                    weekend plan
data/, results/          ignored by git except .gitkeep
```

## Units
rMD17 is in kcal/mol and kcal/mol/Å. All conversion to eV happens in `src/rmd17_surrogate/data.py`.
Reported errors are in meV and meV/Å.

## Limitations
- Single small molecule family; no claim about transferability.
- Ensemble uncertainty and scaling are stubs until implemented.
- Compare only against published numbers with the same training-set size.

## License
MIT. Cite via `CITATION.cff`. rMD17 data: CC0 (Christensen & von Lilienfeld, 2020).
