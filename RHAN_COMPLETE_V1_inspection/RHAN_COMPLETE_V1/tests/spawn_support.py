"""Module-level targets for the spawn tests (the worker processes import them by name, so they cannot live inside a test function)."""
import os
import time

from rhan.training.spawn import in_worker


def report_env():
    return {"rank": int(os.environ["RANK"]), "world": int(os.environ["WORLD_SIZE"]), "local_rank": int(os.environ["LOCAL_RANK"]),
            "spawned": in_worker(), "backend": os.environ.get("RHAN_DIST_BACKEND")}


def fail_on_rank_one(msg="boom"):
    if int(os.environ["RANK"]) == 1:
        raise ValueError(msg)
    time.sleep(30)                                   # rank 0 would run on: the launcher must terminate it
    return "unreachable"


def wait_for_stop(session, limit_s=30.0):
    """Returns how long it took this worker to see the controller's stop request (``session`` arrives as a FileFlagSession)."""
    t0 = time.time()
    while not session.should_stop():
        if time.time() - t0 > limit_s:
            return None
        time.sleep(0.05)
    return {"seen_after_s": time.time() - t0, "reason": session.reason}


def allreduce_sum():
    """A real collective over the process group the trainer would use: proves the env wiring (MASTER_ADDR/PORT, RANK, WORLD_SIZE) is complete."""
    import torch
    import torch.distributed as dist
    from rhan.training import gpu
    d = gpu.init_distributed()
    t = torch.tensor([float(d.rank + 1)])
    dist.all_reduce(t)
    return {"sum": float(t.item()), "world": d.world, "initialized": d.initialized}
