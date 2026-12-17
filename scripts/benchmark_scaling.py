#!/usr/bin/env python3
"""TODO: turn training logs from NGPU = 1, 2, (4) into a scaling table and plot.

Plan:
  1. Run scripts/train_ddp.sh for NGPU in {1, 2, 4} with the same epochs and per-GPU batch size.
  2. Parse seconds per epoch from results/logs/*ddp*.log (check the log format of your MACE version).
  3. speed-up(k) = t(1) / t(k); efficiency(k) = speed-up(k) / k.
  4. Save results/figures/scaling.png and a CSV. State whether the global batch grows with k
     (weak scaling) or is held fixed (strong scaling) -- do not mix the two.
"""
raise SystemExit("not implemented yet -- see the plan in this file's docstring")
