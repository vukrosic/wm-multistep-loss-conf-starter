"""Every number in the paper, from runs/new.jsonl. Runs over 10 s are dropped.

    python3 analysis/summary.py
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = {}
for l in open(os.path.join(ROOT, "runs", "new.jsonl")):
    r = json.loads(l); R[r["tag"]] = r
DROP = [t for t, r in R.items() if r["wall_s"] > 10]
TASKS, KS, WS, NS, HS, STEPS = ["push", "wind"], [1, 2, 3, 5, 8], [64, 128, 256], [60, 300], [5, 10], [750, 1500, 3000, 4500, 9000]


def s(task, k, w, n, H, key="success", st=1500, sfx=""):
    """Mean over the two report-episode sets (192 episodes); None if missing or over 10 s."""
    st_s = "" if st == 1500 else f"-st{st}"
    try: v = [R[f"{task}-k{k}-w{w}-n{n}-H{H}{st_s}{sfx}-e{e}"] for e in (0, 1)]
    except KeyError: return None
    if any(x["wall_s"] > 10 for x in v): return None
    return float(np.mean([x[key] for x in v]))


def diffs(ka, kb, st, cells):
    d = [s(t, ka, w, n, H, st=st) - s(t, kb, w, n, H, st=st) for t, w, n, H in cells
         if s(t, ka, w, n, H, st=st) is not None and s(t, kb, w, n, H, st=st) is not None]
    return np.array(d)


if __name__ == "__main__":
    print(f"{len(R)} runs, {len(DROP)} over 10 s dropped: {DROP}")
    print(f"kept runs: wall {min(r['wall_s'] for t, r in R.items() if t not in DROP):.2f}-{max(r['wall_s'] for t, r in R.items() if t not in DROP):.2f} s")
    f = lambda x: "  -  " if x is None else f"{x:.3f}"
    print("\nSuccess at 1500 steps (default), by task / data / horizon / width, k = 1 2 3 5 8")
    for t in TASKS:
        for n in NS:
            for H in HS:
                for w in WS:
                    print(f"{t} n{n} H{H} w{w}: " + " ".join(f(s(t, k, w, n, H)) for k in KS)
                          + " | val " + " ".join(f(s(t, k, w, n, H, "val_loss")) for k in KS))
    cells = [(t, w, n, H) for t in TASKS for w in WS for n in NS for H in HS]
    for ka in [2, 3, 5, 8]:
        d = diffs(ka, 1, 1500, cells)
        print(f"1500 steps, k{ka} - k1 over {len(d)} cells: mean {d.mean():+.3f}, wins {np.sum(d > 0)}/{len(d)}, range {d.min():+.3f}..{d.max():+.3f}")
    c300 = [(t, w, 300, H) for t in TASKS for w in WS for H in HS]
    for ka in [2, 3]:
        d = diffs(ka, 1, 1500, c300); print(f"1500 steps, 300 traj, k{ka} - k1: mean {d.mean():+.3f}, wins {np.sum(d > 0)}/{len(d)}")
    c4 = [(t, w, n, H) for t in TASKS for w in [64, 128] for n in NS for H in HS]
    for st in [1500, 4500]:
        for ka in [2, 3]:
            d = diffs(ka, 1, st, c4)
            print(f"{st} steps (w64/128, both data sizes), k{ka} - k1 over {len(d)} cells: mean {d.mean():+.3f}, wins {np.sum(d > 0)}/{len(d)}, range {d.min():+.3f}..{d.max():+.3f}")
    print("\nEqual extra compute, 300 traj, 1500 steps unless noted: k1 | k1 batch 768 | k1 4500 steps | k2 | k3 | k1 9000 steps")
    for t in TASKS:
        for w in [64, 128]:
            for H in HS:
                print(f"{t} w{w} H{H}: {f(s(t,1,w,300,H))} | {f(s(t,1,w,300,H,sfx='-b768'))} | {f(s(t,1,w,300,H,st=4500))} | "
                      f"{f(s(t,2,w,300,H))} | {f(s(t,3,w,300,H))} | {f(s(t,1,w,300,H,st=9000))}")
    eq = [(s(t, 1, w, 300, H, sfx="-b768"), s(t, 3, w, 300, H)) for t in TASKS for w in [64, 128] for H in HS]
    print("k1 batch 768 - k3 (same targets per step):", " ".join(f"{a-b:+.3f}" for a, b in eq), f"mean {np.mean([a-b for a,b in eq]):+.3f}")
    eq = [(s(t, 1, w, 300, H, st=4500), s(t, 3, w, 300, H)) for t in TASKS for w in [64, 128] for H in HS]
    print("k1 4500 steps - k3 1500 steps (same model calls):", " ".join(f"{a-b:+.3f}" for a, b in eq), f"mean {np.mean([a-b for a,b in eq]):+.3f}")
    print("\nTraining-length curve, w128, 300 traj: steps 750 1500 3000 4500 (9000 for k1)")
    for t in TASKS:
        for H in HS:
            for k in [1, 2, 3]:
                print(f"{t} H{H} k{k}: " + " ".join(f(s(t, k, 128, 300, H, st=st)) for st in STEPS)
                      + " | val " + " ".join(f(s(t, k, 128, 300, H, 'val_loss', st=st)) for st in STEPS)
                      + " | roll " + " ".join(f(s(t, k, 128, 300, H, 'roll_err', st=st)) for st in STEPS))
    print("\nlr 1e-3 (default 3e-3), 300 traj, 1500 steps: k = 1 2 3 5 8")
    for t in TASKS:
        for w in [64, 128]:
            for H in HS:
                print(f"{t} w{w} H{H}: " + " ".join(f(s(t, k, w, 300, H, sfx='-lr1e-3')) for k in KS))
