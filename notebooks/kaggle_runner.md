# Running on Kaggle (free, T4 x2)

Settings (right sidebar): Accelerator = **GPU T4 x2**, Internet = **On**. Download results before
the session ends -- storage is not kept.

Cell 1 -- setup
```python
!git clone https://github.com/YOUR-USER/gnn-surrogate-rmd17.git
%cd gnn-surrogate-rmd17
!pip install -q mace-torch ase
```

Cell 2 -- data (rMD17 tarball is about 1 GB, CC0)
```python
!mkdir -p data/raw && cd data/raw && wget -q https://archive.materialscloud.org/record/file?record_id=466\&filename=rmd17.tar.bz2 -O rmd17.tar.bz2
!cd data/raw && tar xjf rmd17.tar.bz2 && ls
```
If that URL fails, open https://archive.materialscloud.org/record/466 in a browser, copy the file
link, or upload the tarball as a Kaggle dataset and read it from `/kaggle/input/`.

Cell 3 -- prepare and smoke-test
```python
!python scripts/prepare_rmd17.py --npz data/raw/rmd17/npz_data/rmd17_aspirin.npz --out data/processed/aspirin
!MOL=aspirin EPOCHS=2 bash scripts/train_mace.sh
```

Cell 4 -- full run, as a script (not inside the notebook process) for multi-GPU
```python
!NGPU=2 MOL=aspirin bash scripts/train_ddp.sh
```

Last cell -- save what you need
```python
!zip -r results.zip results/logs results/figures
```
