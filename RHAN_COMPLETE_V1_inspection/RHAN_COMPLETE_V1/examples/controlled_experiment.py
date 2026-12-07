"""W7, the causal experimental engine, on a SIMULATED closed-space structural causal model.

Three causal hypotheses share one observational joint distribution (X causes Y, Y causes X, and a latent common cause of both): no amount of observational
data separates them, interventions do.  The simulator holds the hidden truth; the engine sees only outcomes.
  1. the engine ranks candidate experiments by expected information gain per cost and runs them within a budget;
  2. every outcome is provenance SIMULATED, hash-chained in a causal log, and the conclusion carries a claim whose scope says it is about the simulation;
  3. the claim is re-derived from the log alone (``verify_claim``);
  4. with OBSERVATIONAL data only, the engine honestly reports 'unresolved' instead of guessing;
  5. a truth OUTSIDE the hypothesis space (a collider, against chain-class hypotheses) is flagged by the goodness-of-fit guard when enough data are available.
     The guard's power at the small in-space budget is LOW (decision D-021) - the data-rich protocol below is what shows it working.

Nothing here touches real-world data or the evidence ledger: W7 outcomes are SIMULATED and the ledger admits only OBSERVED evidence.

    python examples/controlled_experiment.py
"""
import _common  # noqa: F401  (puts the repository on sys.path)
from rhan.causal import Budget, CausalLog, CEEEngine, SimulatorExecutor, do, observe, verify_claim
from rhan.causal.families import three_variable_family, two_variable_family
from rhan.simulator.causal_sandbox import CausalSandbox


def main() -> None:
    space = two_variable_family()
    truth = space[0]                                              # X -> Y: known to the simulator only
    candidates = (observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2))
    print("hypotheses:", [h.hid for h in space], "| hidden truth:", truth.hid, "(the engine never sees it)\n")

    log = CausalLog(log_id="example-w7")
    eng = CEEEngine(space, SimulatorExecutor(CausalSandbox(truth), seed=7, executor_id="sandbox:example"), None, log=log, budget=Budget(max_cost=12), seed=7)
    print("expected information gain of each candidate, before any data:")
    for e in eng.plan(candidates):
        print(f"  {e.experiment.eid:<14} EIG {e.eig:6.3f} nats   cost {e.cost:4.1f}   EIG/cost {e.eig_per_cost:6.3f}   separates {len(e.separates)} pair(s)")
    c = eng.run(candidates)
    print(f"\nafter {len(eng.outcomes)} experiments: {c.kind.upper()} -> {c.top}   posterior {[(h, round(p, 3)) for h, p in c.posterior]}")
    print("reason:", c.reason)
    for claim in c.claims:
        print(f"claim {claim.claim_id[:12]}: {claim.statement}\n  scope: {claim.scope}\n  provenance of every supporting outcome: {sorted(set(claim.executor_provenance))}"
              f" | about the real world: {claim.about_real_world} | reliability: {claim.reliability.value}")
        print("  re-derived from the log alone:", verify_claim(claim, log, space))
    print("causal log verified:", log.verify().ok, "| entries:", len(log))

    obs_only = CEEEngine(space, SimulatorExecutor(CausalSandbox(truth), seed=7, executor_id="sandbox:obs-only"), None, log=CausalLog(log_id="obs-only"), seed=7)
    obs_only.execute(observe(500))
    o = obs_only.conclude()
    print(f"\nobservational data only (500 samples): {o.kind.upper()}; credible set {list(o.credible_set)}  (the three hypotheses cannot be told apart this way)")

    chain = three_variable_family()
    collider = three_variable_family(with_collider=True)[3]       # NOT in the engine's space
    oos = CEEEngine(chain, SimulatorExecutor(CausalSandbox(collider), seed=3, executor_id="sandbox:collider"), None, log=CausalLog(log_id="oos"), seed=3)
    for e in (observe(200), do("X", 1, 200), do("Y", 1, 200), do("Z", 1, 200)):
        oos.execute(e)
    r = oos.conclude()
    print(f"\ntruth outside the space (collider vs chain-class hypotheses), data-rich protocol: {r.kind.upper()}  (goodness-of-fit p = {r.gof_p})")
    print("  a posterior that ignored the guard would have put", round(float(oos.posterior.max()), 3), "on a hypothesis that is wrong by construction")


if __name__ == "__main__":
    main()
