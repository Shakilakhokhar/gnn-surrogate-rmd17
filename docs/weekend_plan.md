# Weekend plan for this project

Rule: get the accuracy table first, scaling second, polish last.

## Block 1 -- local, no GPU
- [ ] `pip install -r requirements.txt` (PyTorch first), `pytest` passes
- [ ] Download rMD17 (about 1 GB) and run `scripts/prepare_rmd17.py` for one molecule (aspirin)

## Block 2 -- Kaggle T4 x2 (free)
- [ ] 2-epoch smoke test with `scripts/train_mace.sh` -- fix any flag errors from your MACE version
- [ ] Full training, 3 seeds, `scripts/evaluate.py` -> MAE table (energy meV, forces meV/A)
- [ ] Compare against published rMD17 numbers for the same training-set size (cite the source)
- [ ] `scripts/train_ddp.sh` with NGPU=1 and 2, record time per epoch

## Block 3 -- write-up
- [ ] Ensemble uncertainty (`scripts/ensemble_uncertainty.py`) if time allows
- [ ] README: results table, scaling plot, exact versions and seeds, limitations
- [ ] Tag a release (optional Zenodo DOI)
