# Exploratory: run every candidate experiment once before any conclusion, then the normal planner.
import dataclasses, time, json
import numpy as np
from rhan.orchestration.stage_causal import families, outside_cases, _ci
from rhan.causal import CEEEngine, CausalLog, SimulatorExecutor
from rhan.simulator.causal_sandbox import CausalSandbox

def run(f, truth, n, key, seed):
    cand = tuple(dataclasses.replace(e, n=n) for e in f.candidates)
    ex = SimulatorExecutor(CausalSandbox(truth), seed=seed, executor_id=key)
    eng = CEEEngine(f.space, ex, None, log=CausalLog(log_id=key), budget=f.budget, seed=seed)
    for e in cand:
        eng.execute(e)
    c = eng.conclude()
    return eng.run(cand) if c.kind == "unresolved" else c

def fmt(k, m):
    c = _ci(k, m); return f"{c['estimate']:.3f} [{c['lo']:.3f},{c['hi']:.3f}] ({k}/{m})"

R = 100
for n in (10, 20, 40, 80):
    t = time.time()
    for case in outside_cases():
        cs = [run(case.family, case.truth, n, f"x:{case.name}:{n}:{r}", 910000 + r) for r in range(R)]
        print(f"n={n} OUTSIDE {case.name}: flagged {fmt(sum(c.kind=='out_of_space' for c in cs), R)} falsely_identified {fmt(sum(c.kind=='identified' for c in cs), R)}", flush=True)
    for f in families():
        rng = np.random.default_rng(77)
        ks = [int(rng.integers(len(f.space))) for _ in range(R)]
        cs = [run(f, f.space[k], n, f"i:{f.name}:{n}:{r}", 920000 + r) for r, k in enumerate(ks)]
        ident = [(c, k) for c, k in zip(cs, ks) if c.kind == "identified"]
        print(f"n={n} INSIDE {f.name}: false_alarm {fmt(sum(c.kind=='out_of_space' for c in cs), R)} identified_correct {fmt(sum(c.top==f.space[k].hid for c,k in ident), R)} wrong_among_identified {sum(c.top!=f.space[k].hid for c,k in ident)}/{len(ident)}", flush=True)
    print(f"n={n} took {time.time()-t:.0f}s", flush=True)
print("DONE")
