"""Forecasts of unobserved views: provenance PREDICTED, never evidence.

``Session.forecast`` asks the world model (W4) what it expects from candidate views that have NOT been acquired: expected visibility, feature spread,
predicted confidence and epistemic disagreement of the ensemble.  This example checks three things that must hold:
  1. the forecast's provenance is PREDICTED;
  2. asking for it changes neither the ledger nor the belief (same head, same belief hash);
  3. the ledger REFUSES a PREDICTED record if someone tries to file the forecast as evidence.
Then the cheapest forecast view is actually acquired and the forecast visibility is compared with the revealed one - ONE sequence, an illustration of the
interface and not a measurement of forecast skill (that is stage S5 / gate G6, with confidence intervals over many sequences).

    python examples/world_model_prediction.py --run-dir runs/smoke
"""
import dataclasses

from _common import load, parse
from rhan.core.errors import ProvenanceError
from rhan.core.provenance import Provenance


def main() -> None:
    args = parse(__doc__, sequences=3)
    dr = load(args.run_dir, args.sequences, max_views=6, budget=50.0)
    if dr.system.world is None:
        raise SystemExit("this run has no world model (stage S5 not DONE)")
    key = dr.keys[0]
    world = dr.world(key)
    s = dr.system.session(key)
    r = world.initial()
    s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=-1, cost=0.0, budget_remaining=len(world.offered()))
    cands = sorted(world.offered(), key=lambda v: v.cid)
    head, bhash = s.ledger.head, s.snapshot.belief_hash
    fc = s.forecast([v.camera for v in cands], [v.frame_id for v in cands])
    print(f"sequence {key}: {len(cands)} candidate views, 1 observed")
    print(f"forecast provenance: {fc.provenance.value}  ({fc.note})")
    print(f"{'cid':>4} {'cost':>5} {'pred_vis':>9} {'feat_std':>9} {'pred_conf':>10} {'epistemic':>10}")
    for i, v in enumerate(cands):
        g = fc.signals[i]
        print(f"{v.cid:>4} {v.cost:>5.2f} {g['pred_vis']:>9.3f} {g['pred_feat_std']:>9.3f} {g['pred_conf']:>10.3f} {g['pred_epi']:>10.3f}")
    assert fc.provenance is Provenance.PREDICTED
    assert s.ledger.head == head and s.snapshot.belief_hash == bhash
    print("\nledger head and belief hash are unchanged by forecasting: True")

    rec = dataclasses.replace(s.ledger.evidence_records()[0], provenance=Provenance.PREDICTED)
    try:
        s.ledger.append_evidence(rec)
        print("ledger accepted a PREDICTED record: THIS WOULD BE A BUG")
    except ProvenanceError as e:
        print("ledger refuses a PREDICTED record as evidence:", str(e)[:100])

    pick = min(cands, key=lambda v: (v.cost, v.cid))
    got = world.acquire(pick.cid)
    i = cands.index(pick)
    print(f"\nacquired view {pick.cid}: forecast visibility {fc.signals[i]['pred_vis']:.3f}, revealed visibility {got.visibility:.3f}")
    s.observe(got.features, frame_id=got.frame_id, camera=got.camera, visibility=got.visibility, quality=got.quality, cid=pick.cid, cost=got.cost,
              budget_remaining=len(world.offered()))
    print("only the acquired view entered the ledger:", len(s.ledger.evidence_records()), "evidence records, all", {e.provenance.value for e in s.ledger.evidence_records()})


if __name__ == "__main__":
    main()
