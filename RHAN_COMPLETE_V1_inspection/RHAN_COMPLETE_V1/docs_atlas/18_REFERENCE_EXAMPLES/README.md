# 18 — Reference Examples

Public API examples in examples/:

    from rhan.api.pipeline import RHANSystem, ViewSpec
    from rhan.api.replay import ReplayWorld, drive

    system = RHANSystem.from_run("runs/smoke")
    s = system.session("object-17")
    s.observe(features, frame_id=0, camera=cam, visibility=1.0, quality=1.0, cid=-1, cost=0.0, budget_remaining=5)
    d = s.decide()          # ACCEPT/RETAIN/REVISE/REQUEST_EVIDENCE/ABSTAIN
    plan = s.plan([...], remaining_cost=3.0)
    fc = s.forecast([cam_a, cam_b], [3, 4])   # PREDICTED, never evidence
    final = s.finalize()

drive(system, world, mode="plan" | Policy) runs against a recorded ReplayWorld.
describe() returns strict JSON of what the system was built from.
