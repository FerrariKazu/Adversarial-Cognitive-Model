"""Active observation: which view next?  The system's planner against a random baseline, under EQUAL conditions.

Both arms replay the same recorded sequence with the same seed: the same free initial view, the same candidate views, the same cost model, the same budget and
the same belief engine.  Only the choice of the next view differs - the planner proposes (``Session.plan``: engine verdict first, then the information-gain
ranking), the baseline picks uniformly at random.  The arms' ``condition_hash`` and initial evidence id are asserted equal before anything is compared.

Read the result for what it is: a handful of sequences on a smoke fixture, an illustration of the mechanics.  Whether planning helps is measured by stages
S7 / S9 with sequence-cluster bootstrap CIs, and on the smoke fixture those measurements do NOT show a significant advantage - see docs/LIMITATIONS.md.

    python examples/active_observation.py --run-dir runs/smoke --sequences 8
"""
import math

import numpy as np

from _common import load, parse
from rhan.active_perception import RandomPolicy
from rhan.api.replay import drive


def nll(res, truth: str) -> float:
    return -math.log(max(res.session.belief()[truth], 1e-12))


def main() -> None:
    args = parse(__doc__, sequences=8)
    dr = load(args.run_dir, args.sequences, max_views=6, budget=4.0)
    rows = []
    print(f"{'sequence':<10} {'arm':<8} {'views':>5} {'spent':>6} {'decision':<16} {'true':<8} {'top':<8} {'NLL(true)':>9}   acquired")
    for i, key in enumerate(dr.keys):
        truth = dr.class_names[dr.world(key).truth()]
        a = drive(dr.system, dr.world(key, seed=i), "plan")
        b = drive(dr.system, dr.world(key, seed=i), RandomPolicy(i))
        assert a.condition_hash == b.condition_hash and a.initial_view_id == b.initial_view_id, "arms must start from identical conditions"
        for name, r in (("planner", a), ("random", b)):
            print(f"{key:<10} {name:<8} {r.n_obs:>5} {r.spent:>6.2f} {r.decision.decision.value:<16} {truth:<8} {r.decision.top_class:<8} {nll(r, truth):>9.3f}   {r.cids}")
        rows.append((a.n_obs, b.n_obs, nll(a, truth), nll(b, truth)))
    m = np.array(rows)
    print(f"\nover {len(rows)} sequences (same conditions each):  mean views planner {m[:, 0].mean():.2f} vs random {m[:, 1].mean():.2f};  "
          f"mean NLL planner {m[:, 2].mean():.3f} vs random {m[:, 3].mean():.3f}")
    print("This is not a test: n is tiny and the fixture is synthetic.  Condition hash equal in every pair: True.")
    first = drive(dr.system, dr.world(dr.keys[0], seed=0), "plan")
    print("\nwhat the planner proposed for", dr.keys[0], "(provenance INFERRED: proposals are not evidence;\n"
          "'fallback=True, note=no-primary' means no primary controller is configured here: the deterministic planner IS the planner):")
    for p in first.session.trace()["proposals"]:
        print(f"  {p['kind']:<8} cid={p['cid']} source={p['source']} fallback={p['fallback_used']} note={p['note']!r} :: {p['reason'][:80]}")


if __name__ == "__main__":
    main()
