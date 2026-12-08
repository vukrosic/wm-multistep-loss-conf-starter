# Research direction

- Question (one sentence): When does training a world model on its own multi-step rollouts help planning, and does it beat spending the same compute on one-step training?
- One-sentence result: A 2- or 3-block loss raises planning success by 0.07 at 1,500 training steps but not at 4,500 steps, and one-step training with the same extra compute wins by 0.20; longer losses hurt.
- Findings (numbers, runs, how they were checked): 508 runs (12 over 10 s dropped): rollout loss 1/2/3/5/8 blocks x width 64/128/256 x 60/300 trajectories x horizon 5/10 x push/wind, each on two sets of 96 test episodes, plus batch 768, learning rate 1e-3 and 750-9,000 training steps. At 1,500 steps 2-block beats one-step in 20/24 settings (+0.050), 8-block loses in 19/20 (-0.136). In 16 settings at both lengths: 2-block +0.070 and 3-block +0.075 at 1,500 steps, -0.010 and -0.030 at 4,500. One-step 4,500 steps vs 3-block 1,500 steps (same model calls): +0.196 in 8/8 settings. 12 runs rerun exactly by `reproduce.sh`.
- Who it is for (one sentence): Anyone training world models for planning who is deciding whether to add a multi-step loss.
- What is not shown yet: noisy dynamics, pixel inputs and latent models, data so scarce that long training overfits, other planners.
