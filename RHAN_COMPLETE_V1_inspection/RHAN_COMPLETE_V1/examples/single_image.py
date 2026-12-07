"""One observation -> one provenance-bound evidence record -> a belief and a decision.

What it shows
  * the first (free) view of a recorded DEV sequence goes through ``Session.observe`` - the same record factory stage S4 evaluated;
  * the decision comes from the belief by the W3 rule alone, and its reliability label is UNVALIDATED: nothing here is "calibrated";
  * the SAME evidence yields ABSTAIN when no further view can be requested and REQUEST_EVIDENCE when one can: abstaining is a decision, not a failure;
  * the API refuses a malformed vector (wrong length, NaN) instead of guessing.

``observe`` takes the vector the semantic head consumes.  Producing it from pixels needs the frozen encoder (stage S0 on the machine that holds the weights).

    python examples/single_image.py --run-dir runs/smoke
"""
import numpy as np

from _common import load, parse, show
from rhan.core.errors import ConfigError


def main() -> None:
    args = parse(__doc__, sequences=3)
    dr = load(args.run_dir, args.sequences)
    world = dr.world(dr.keys[0])
    first = world.initial()                                           # what a camera hands over for the first view
    s = dr.system.session("single-image-demo")
    s.observe(first.features, frame_id=first.frame_id, camera=first.camera, visibility=first.visibility, quality=first.quality, budget_remaining=0)
    print("decision :", show(s.decide()), " <- no further view can be requested")
    s2 = dr.system.session("single-image-demo-more")                 # the same record, but another view could still be asked for
    s2.observe(first.features, frame_id=first.frame_id, camera=first.camera, visibility=first.visibility, quality=first.quality, budget_remaining=3)
    print("decision :", show(s2.decide()), " <- same evidence, 3 more views available")
    print("belief   :", {k: round(v, 3) for k, v in s.belief().items()})
    rec = s.ledger.evidence_records()[0]
    print("record   : provenance =", rec.provenance.value, "| post-hoc probability vector attached =", rec.scores.calibrated is not None,
          f"| reliability status = {s.decide().reliability} (no passed certificate: do NOT read these probabilities as calibrated) | model =", rec.scores.model_id)
    print("ledger   :", len(s.ledger), "entries, head", s.ledger.head[:16], "| verified:", s.ledger.verify().ok)
    for what, bad in (("wrong length", first.features[:-1]), ("NaN", np.full_like(first.features, np.nan))):
        try:
            s.observe(bad, frame_id=99)
        except ConfigError as e:
            print(f"refused  : {what}: {e}")
    print("ledger after the refused calls:", len(s.ledger), "entries (unchanged)")
    print("recorded label (evaluator only, revealed after the decision):", dr.class_names[world.truth()])


if __name__ == "__main__":
    main()
