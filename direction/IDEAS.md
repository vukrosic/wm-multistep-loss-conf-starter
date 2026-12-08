# Open questions

Each run takes 1-10 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --width 128 --traj 300 --H 10 --roll_k 2 --steps 4500 --tag NAME --out runs/ideas.jsonl`.

1. **Noisy dynamics.** Benechehab et al. (2024) find multi-step losses more useful under noise. Add action noise to `testbed/world.py` and rerun the 4,500-step comparison: does a converged gain appear?
2. **Late multi-step loss.** Train 3,000 one-step steps, then 1,500 steps with `--roll_k 2` (needs a flag): does a short multi-step phase at the end help a converged model?
3. **Decaying weights.** Weight unrolled step j by 0.5^j (one line in `train`): do long losses stop hurting?
4. **Scarce data.** `--traj 20,40` at 4,500 and 9,000 steps: when long one-step training overfits, does the multi-step loss act as a regulariser?
5. **Planner horizon 20.** `--H 20`: do longer plans, where compounding error grows, bring back a gain at convergence?
6. **Equal wall time.** Rerun Figure 2a at equal seconds instead of equal model calls, since unrolled losses also cost backward passes through the rollout.
