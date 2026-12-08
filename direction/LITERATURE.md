# Closest published work

Closest paper: Benechehab et al. 2024, arXiv id: 2402.03146 (A multi-step loss function for robust learning of the dynamics in model-based RL): a weighted sum of errors at several horizons; one-step models are strong baselines when dynamics are deterministic, multi-step losses help more under noise.

Gap this starter takes: Benechehab et al. and Lutter et al. 2021 (arXiv 2109.14311, dynamics models for model-predictive agents: multi-step loss gain varies by system, cost grows with horizon) compare losses at one training budget. Nobody varies training length and matches compute to ask whether the multi-step gain survives a converged one-step model. Also close: Hafner et al. 2019 (arXiv 1811.04551, latent overshooting), Hansen et al. 2022 (arXiv 2203.04955, TD-MPC unrolled loss), Benechehab et al. 2023 (arXiv 2310.05672, multi-timestep models), arXiv 1907.03613 (multi-step loss for locomotion MPC).

Verdict: PARTLY KNOWN. Multi-step losses are studied; the finding that their planning gain is an undertraining effect, beaten by compute-matched one-step training, is not reported.
