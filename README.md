<!-- starter-top:start -->
# Multi-Step Losses Help World-Model Planning Only Before Training Converges

**Paper starter** · World models for planning · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When does training a world model on its own multi-step rollouts help planning, and does it beat spending the same compute on one-step training?

**Result:** A 2- or 3-block loss raises planning success by 0.07 at 1,500 training steps but not at 4,500 steps, and one-step training with the same extra compute wins by 0.20; longer losses hurt.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/wm-multistep-loss-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/wm-multistep-loss-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/wm-multistep-loss-conf-starter
cd wm-multistep-loss-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 1-10 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --width 128 --traj 300 --H 10 --roll_k 2 --steps 4500 --tag NAME --out runs/ideas.jsonl`.

**Noisy dynamics.** Benechehab et al. (2024) find multi-step losses more useful under noise. Add action noise to `testbed/world.py` and rerun the 4,500-step comparison: does a converged gain appear?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Multi-Step Losses Help World-Model Planning Only Before Training Converges".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
MLP world models are trained on logged trajectories of two 2D pushing tasks with a one-step loss or a 2- to 8-block rollout loss, then used by a random-shooting planner. At the usual 1,500 training steps a 2- or 3-block loss raises planning success by 0.07 on average, but at 4,500 steps the gain is gone (-0.01 and -0.03), and the same extra compute spent on one-step training wins by 0.20. Losses of 5 or 8 blocks hurt. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: training a world model on its own multi-step predictions only helps when it has not been trained long enough, and simply training the ordinary one-step model longer helps more.

| Path | What it is |
|---|---|
| `testbed/world.py` | Small 2D control tasks in numpy (push and wind are used here), scripted experts, test episodes. |
| `testbed/wm.py` | MLP world model predicting the state change per 5-step action block, with `--roll_k` (k-block rollout loss), `--steps`, `--batch`, `--lr`; random-shooting MPC; `--ep_set` picks the 96 test episodes. One JSON row per run with success, one-step validation error, 5-block rollout error and timings. |
| `runs/new.jsonl` | All 508 runs (1.3-14.4 s; the 12 over 10 s are left out of every number). `runs/jobs1-6.jsonl` list them: push and wind grids, compute controls and learning rate, 4,500 and 9,000 steps, the training-length curve, 5- and 8-block losses at 4,500 steps. |
| `runs/summary.txt` | Every number in the paper, printed by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published training losses and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each success rate and validation error. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 25 s
for i in 1 2 3 4 5 6; do python3 analysis/run_many.py runs/jobs$i.jsonl runs/new.jsonl; done   # all 508 runs, about 20 min
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: MLP world models of width 64-256 on 4-number states, 192 test episodes per setting, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
