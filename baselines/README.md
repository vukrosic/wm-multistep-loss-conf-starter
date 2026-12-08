# Baselines: 5 published world-model training losses

Every row trains `testbed/wm.py` (width 128, 300 logged trajectories, half random and half noisy expert, Adam 3e-3 with cosine decay, batch 256) and plans with random shooting, 256 plans of horizon 10 blocks, over 192 test episodes. Only the number of unrolled blocks in the loss (`--roll_k`) changes. Success at 1,500 and 4,500 training steps.

| # | Loss | Source | push 1,500 | push 4,500 | wind 1,500 | wind 4,500 |
|---|---|---|---|---|---|---|
| 1 | One-step (next-state) loss | Chua et al. 2018, arXiv:1805.12114 | 0.359 | 0.714 | 0.203 | 0.380 |
| 2 | 2-block weighted multi-step loss (uniform weights) | Benechehab et al. 2024, arXiv:2402.03146 | 0.510 | 0.688 | 0.302 | 0.354 |
| 3 | 3-block multi-step loss for MPC models | Lutter et al. 2021, arXiv:2109.14311 | 0.526 | 0.635 | 0.255 | 0.313 |
| 4 | 5-block unrolled loss (TD-MPC horizon) | Hansen et al. 2022, arXiv:2203.04955 | 0.464 | 0.661 | 0.276 | 0.333 |
| 5 | 8-block overshooting loss | Hafner et al. 2019, arXiv:1811.04551 | 0.297 | over 10 s | 0.224 | over 10 s |

Compute controls: one-step loss with batch 768 at 1,500 steps scores 0.568 (push) and 0.339 (wind); one-step training for 9,000 steps scores 0.724 and 0.411.
