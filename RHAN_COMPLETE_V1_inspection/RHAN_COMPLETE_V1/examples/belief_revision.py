"""Belief revision: consistent evidence is reinforced; contradicting evidence is detected, the belief moves, and each revision is explained.

Two recorded DEV sequences of DIFFERENT classes, both of which the system classifies correctly on its own, are fed into ONE session: views of A first
(consistent, so the belief is reinforced), then views of B (which contradict it).  This is an INJECTED contradiction - the same kind of stress test as
gate G5's contradiction arm - and not a realistic scene: no physical object produces both.  For every record the engine reports what kind of revision it was
(INITIAL / SUPPORT / WEAKENED / CONTRADICTED / ...), how the evidence was classified (supporting, weak, contradictory, unreliable, redundant) and the
resulting decision with its reasons.  Nothing is hidden by averaging: every step is a ledger entry.

    python examples/belief_revision.py --run-dir runs/smoke --sequences 12
"""
from _common import load, parse
from rhan.api.replay import drive


def correct_on_its_own(dr):
    out = {}
    for k in dr.keys:
        r = drive(dr.system, dr.world(k), "plan")
        truth = dr.class_names[dr.world(k).truth()]
        if r.decision.top_class == truth:
            out[k] = truth
    return out


def main() -> None:
    args = parse(__doc__, sequences=12)
    dr = load(args.run_dir, args.sequences, max_views=8, budget=50.0)
    ok = correct_on_its_own(dr)
    pair = next(((a, b) for a in ok for b in ok if ok[a] != ok[b]), None)
    if pair is None:
        raise SystemExit(f"no two sequences of different classes were classified correctly among {len(dr.keys)}: run with a larger --sequences")
    a, b = pair
    wa, wb = dr.world(a), dr.world(b)
    s = dr.system.session("belief-revision-demo")
    print(f"A = {a} (class {ok[a]})   B = {b} (class {ok[b]})\n")
    print(f"{'step':>4} {'from':>4} {'revision':<11} {'evidence':<22} {'decision':<16} {'top':<8} {'p_top':>6} {'n_eff':>6}")
    n = 0

    def feed(tag, r, frame):
        nonlocal n
        s.observe(r.features, frame_id=frame, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=frame, cost=0.0, budget_remaining=3)
        sn = s.snapshot
        c = sn.contradiction
        ev = f"{c['n_supporting']}sup {c['n_weak']}weak {c['n_contradictory']}contra"
        print(f"{n:>4} {tag:>4} {sn.revision['kind']:<11} {ev:<22} {sn.decision.value:<16} {dr.class_names[sn.top_class]:<8} {sn.p_top:>6.3f} {sn.n_eff:>6.2f}")
        n += 1
        return sn

    feed("A", wa.initial(), 0)
    for i, v in enumerate(sorted(wa.offered(), key=lambda v: v.cid)[:2], 1):
        feed("A", wa.acquire(v.cid), i)
    print("   ---- the evidence now comes from a sequence of another class ----")
    feed("B", wb.initial(), 100)
    for i, v in enumerate(sorted(wb.offered(), key=lambda v: v.cid)[:4], 1):
        sn = feed("B", wb.acquire(v.cid), 100 + i)
    print("\nlast revision:", sn.revision["explanation"])
    print("decision reasons:", sn.decision_reasons)
    print("contradiction:", {k: sn.contradiction[k] for k in ("kind", "leading", "competing", "support_weight", "contra_weight")})
    print("ledger:", len(s.ledger), "entries; verified:", s.ledger.verify().ok)


if __name__ == "__main__":
    main()
