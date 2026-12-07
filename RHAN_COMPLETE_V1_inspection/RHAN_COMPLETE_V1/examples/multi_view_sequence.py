"""A multi-view sequence: how belief, effective evidence and the decision move as views arrive.

The views are taken in a fixed order (cheapest first), with no planner, to isolate the evidence side.  Each ``observe`` appends one OBSERVED record; the
belief is re-derived from ALL records by set-mode pooling (long-only information weights: repeated, similar views count for less than the same number
of independent ones - see ``n_eff``).

    python examples/multi_view_sequence.py --run-dir runs/smoke --views 5
"""
from _common import load, parse, show


def main() -> None:
    args = parse(__doc__, sequences=3, extra=[(["--views"], dict(type=int, default=5, help="maximum number of views to take"))])
    dr = load(args.run_dir, args.sequences, max_views=max(args.views, 2), budget=50.0)
    key = dr.keys[0]
    world = dr.world(key)
    s = dr.system.session(key)
    r = world.initial()
    s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=-1, cost=0.0, budget_remaining=len(world.offered()))
    print(f"sequence {key}")
    print(f"{'step':>4} {'view':>5} {'cost':>5}  decision")
    print(f"{0:>4} {'init':>5} {0.0:>5.2f}  {show(s.decide())}")
    step = 0
    while not world.done and step + 1 < args.views:
        offered = sorted(world.offered(), key=lambda v: (v.cost, v.cid))
        if not offered:
            break
        r = world.acquire(offered[0].cid)
        step += 1
        s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=offered[0].cid, cost=r.cost,
                  budget_remaining=len(world.offered()))
        print(f"{step:>4} {offered[0].cid:>5} {r.cost:>5.2f}  {show(s.decide())}")
    fin = s.finalize()                                                # no more evidence can be requested: a pending REQUEST_EVIDENCE becomes ABSTAIN
    print("final   :", show(fin))
    truth = dr.class_names[world.truth()]
    print("evidence records:", s.n_observations, "| spent:", round(s.spent, 2), "| recorded label (evaluator only):", truth,
          "-> the final top class is", "RIGHT" if fin.top_class == truth else "WRONG")
    print("note: a decision is the rule's verdict on a belief, not a claim of correctness.  How often ACCEPTs are right is what gate G5 measures on held-out\n"
          "      sequences - this synthetic smoke fixture is deliberately noisy, so a confident wrong ACCEPT here is expected and is not hidden.")
    print("difference from the W5 environment's own belief over the same views:", f"{world.reference_belief().shape[0]} classes, max |diff| =",
          f"{abs(world.reference_belief() - __import__('numpy').array(list(s.belief().values()))).max():.1e}")


if __name__ == "__main__":
    main()
