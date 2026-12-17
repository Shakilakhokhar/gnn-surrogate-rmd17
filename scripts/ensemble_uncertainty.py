#!/usr/bin/env python3
"""TODO: uncertainty from a small ensemble (3-5 models trained with different seeds).

Plan:
  1. Train SEED=0..4 with scripts/train_mace.sh (same split seed, different training seeds, or
     different split seeds -- say which in the README).
  2. For each test configuration compute the ensemble mean and standard deviation of the
     predicted forces (std over models, then norm or mean over atoms).
  3. Plot |error| of the ensemble mean vs predicted std; report the Spearman correlation and a
     calibration curve. A flat cloud means the uncertainty is not informative -- report that honestly.

Reuse `predict()` from scripts/evaluate.py to avoid duplicating the MACE calling code.
"""
raise SystemExit("not implemented yet -- see the plan in this file's docstring")
