# Multi-Step Losses Help World-Model Planning Only Before Training Converges

## Abstract

Training a world model on its own multi-step rollouts is a common fix for compounding error, and Benechehab et al. (2024) find one-step models a strong baseline on deterministic tasks. We ask when the multi-step loss helps planning and whether it beats spending the same compute on one-step training. MLP world models (width 64-256) are trained on 60 or 300 logged trajectories of two 2D control tasks with 1- to 8-block rollout losses, then used by a random-shooting planner over 192 episodes (508 runs of 1-10 s on one CPU thread). At the usual 1,500 training steps, a 2- or 3-block loss raises success by 0.07 on average (15 of 16 settings), and 5- or 8-block losses hurt. At 4,500 steps the gain is gone (-0.01 and -0.03; 6 and 5 of 16), and the multi-step models end with higher one-step error. The same extra compute spent on the one-step loss wins: three times the steps reaches 0.66 mean success against 0.46 for the 3-block loss.

![](figs/fig1_main.png)

**Figure 1.** (a) Planning success on push (horizon 10, width 128, 300 trajectories) against training steps for one-step and 2-, 3- and 5-block rollout losses. (b) Success minus the one-step model in 16 settings (2 tasks, widths 64 and 128, 60 or 300 trajectories, horizons 5 and 10) at 1,500 and 4,500 training steps.

## 1 Introduction

A one-step world model is trained to predict the next state, but a planner feeds it its own predictions for many steps, so small errors compound. Unrolling the model during training and penalising the error at every step is the standard remedy, from latent overshooting in PlaNet (Hafner et al. 2019) and the 5-step latent unroll of TD-MPC (Hansen et al. 2022) to weighted multi-step losses (Benechehab et al. 2024). Lutter et al. (2021) note that the multi-step loss costs one model call per unrolled step and that its planning gain varies by system.

We test the loss at several training lengths and against compute-matched one-step training, in a planning testbed where one run takes 1-10 s. Contributions. (1) At 1,500 steps, 2- and 3-block losses raise planning success by 0.07 on average; at 4,500 steps they tie or lose. (2) At equal model calls, one-step training wins by 0.20 on average; at an equal number of prediction targets per step, a three-times larger batch wins by 0.08. (3) Losses longer than 3 blocks hurt at every training length we could run.

## 2 Setup

Tasks (`testbed/world.py`): push, where a dot pushes a disk to a goal on a unit table, and wind, where the disk also drifts around the table's centre. The state has 4 numbers; an action is 2 numbers held for 5 simulator steps (one block); success means the disk ends within 0.06 of the goal. Data: 60 or 300 logged trajectories of 24 blocks, half smooth random actions and half a noisy expert. Model (`testbed/wm.py`): a 2-layer MLP of width 64, 128 or 256 predicting the state change, trained with Adam (learning rate 3e-3, cosine decay, batch 256) for 750-9,000 steps. The k-block loss (`--roll_k`) unrolls the model k blocks from a logged state under the logged actions and averages the squared error over the k predictions. Planner: random shooting with 256 plans of horizon 5 or 10 blocks, replanning every block, for 14 blocks. Each setting is run on two disjoint sets of 96 report episodes and success is averaged over the 192 episodes (standard error about 0.035). We also log one-step validation error and 5-block rollout error. Of 508 runs, 12 (8-block losses at width 256 with horizon 10, or at 4,500 steps) took over 10 s and are dropped; the rest took 1.3-9.7 s.

## 3 Results

| Training loss (width 128, 300 trajectories, horizon 10) | push 1,500 | push 4,500 | wind 1,500 | wind 4,500 | wall s (1,500 / 4,500) |
|---|---|---|---|---|---|
| 1. One-step loss (Chua et al. 2018) | 0.359 | **0.714** | 0.203 | **0.380** | 2.6 / 3.8 |
| 2. 2-block loss (Benechehab et al. 2024) | 0.510 | 0.688 | **0.302** | 0.354 | 3.1 / 5.3 |
| 3. 3-block loss (Lutter et al. 2021) | **0.526** | 0.635 | 0.255 | 0.313 | 3.6 / 6.8 |
| 4. 5-block loss (Hansen et al. 2022) | 0.464 | 0.661 | 0.276 | 0.333 | 4.7 / 9.5 |
| 5. 8-block loss (Hafner et al. 2019) | 0.297 | - | 0.224 | - | 6.2 / over 10 |
| one-step, batch 768 | 0.568 | - | 0.339 | - | 3.1 |
| one-step, 9,000 steps | 0.724 | | 0.411 | | 5.6 |

**Table 1.** Planning success after 1,500 or 4,500 training steps. Bold marks the best of the five losses in each column. The last two rows spend extra compute on the one-step loss instead; 9,000 steps is a single training length.

### 3.1 The gain belongs to undertrained models

At 1,500 steps, the 2-block loss beats the one-step loss in 20 of 24 settings (mean +0.050, up to +0.167) and the 3-block loss in 14 of 24 (+0.039); with 300 trajectories the means are +0.085 and +0.073. The 5-block loss averages -0.016 and the 8-block loss -0.136, winning in 1 of 20. Lowering the learning rate to 1e-3 leaves every loss below 0.13 success, a sign that 1,500 steps is short of convergence. In the 16 settings run at both lengths (widths 64 and 128), the 2- and 3-block gains are +0.070 and +0.075 at 1,500 steps and -0.010 and -0.030 at 4,500 steps (Figure 1b). The training curves cross between 3,000 and 4,500 steps (Figure 1a).

### 3.2 One-step training spends the same compute better

A k-block loss makes k model calls per example. Spending those calls on one-step training instead wins in all 8 settings tested (Figure 2a): one-step training for 4,500 steps averages 0.656 against 0.460 for the 3-block loss at 1,500 steps (mean gap +0.196). A one-step batch of 768, which sees as many prediction targets per step as the 3-block loss, averages 0.536 (gap +0.076, 7 wins and 1 tie). At 4,500 steps the multi-step models end with higher one-step validation error than the one-step model (0.070 and 0.082 against 0.063 on push, Figure 2b), and their 5-block rollout error is not lower (0.52-0.56 against 0.45 on push). The one-step model keeps improving to 9,000 steps (validation error 0.041, rollout error 0.28).

## 4 Related work

PlaNet's latent overshooting (Hafner et al. 2019) and TD-MPC's unrolled latent loss (Hansen et al. 2022) carry them into modern world models. Lutter et al. (2021) study dynamics-model design for model-predictive agents and report a system-dependent planning gain from the multi-step loss. Benechehab et al. (2024) weight the losses across horizons and find one-step models strong on deterministic systems and multi-step losses more useful under noise. PETS (Chua et al. 2018) plans with one-step ensembles. This starter differs by varying training length and matching compute, which moves the multi-step gain from a loss property to an undertraining effect.

## 5 Limits and open questions

Deterministic 2D tasks, MLP models on state inputs, one random-shooting planner, one run per cell. Noisy dynamics, where Benechehab et al. (2024) find multi-step losses useful, latent models trained on pixels, and data so scarce that long training overfits may keep a gain at convergence. `direction/IDEAS.md` lists next runs: noisy dynamics, a decaying weight over unrolled steps, a multi-step loss added only late in training, and pixel inputs.

## References

- Benechehab, A., et al. A multi-step loss function for robust learning of the dynamics in model-based reinforcement learning. arXiv:2402.03146, 2024.
- Lutter, M., Hasenclever, L., Byravan, A., Dulac-Arnold, G., Trochim, P., Heess, N., Merel, J., and Tassa, Y. Learning dynamics models for model predictive agents. arXiv:2109.14311, 2021.
- Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Lee, H., and Davidson, J. Learning latent dynamics for planning from pixels. arXiv:1811.04551, 2019.
- Hansen, N., Wang, X., and Su, H. Temporal difference learning for model predictive control. arXiv:2203.04955, 2022.
- Chua, K., Calandra, R., McAllister, R., and Levine, S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models. arXiv:1805.12114, 2018.
- Nagabandi, A., Kahn, G., Fearing, R. S., and Levine, S. Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning. arXiv:1708.02596, 2017.
- Kingma, D. P. and Ba, J. Adam: a method for stochastic optimization. arXiv:1412.6980, 2014.

## Appendix A: Compute and error

![](figs/fig2_compute.png)

**Figure 2.** (a) Mean planning success over 8 settings (2 tasks, widths 64 and 128, horizons 5 and 10, 300 trajectories; dots are settings) for one-step, 2- and 3-block losses at 1,500 steps, a one-step batch of 768, and one-step training for 4,500 steps. (b) One-step validation error against training steps for the one-step and 3-block losses, horizon 5, width 128.
