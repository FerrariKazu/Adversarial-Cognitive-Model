from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .child import plan_child, run_child, promote_child, rollback_child, force_unlock_cli
from .control import control_root_for


def _add_common(p):
    p.add_argument("--parent", required=True, help="parent run directory")
    p.add_argument("--control-root", help="override control root")
    p.add_argument("--json", action="store_true")


def register(subparsers) -> None:
    p = subparsers.add_parser("refine", help="lifelong refinement protocol")
    sub = p.add_subparsers(dest="refine_cmd", required=True)

    pp = sub.add_parser("plan", help="plan a refinement child")
    _add_common(pp)
    pp.add_argument("--batch", help="batch spec path or id")
    pp.add_argument("--rights", choices=["cleared", "research_only"])
    pp.add_argument("--margins", help="margins file")
    pp.add_argument("--reference", help="reference set spec")
    pp.add_argument("--set", action="append", metavar="KEY=VALUE")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--heads", action="store_true")
    pp.add_argument("--pool-parent", dest="pool_parent", action="store_true", default=True)
    pp.add_argument("--no-pool-parent", dest="pool_parent", action="store_false")
    pp.set_defaults(func=_cmd_plan)

    pr = sub.add_parser("run", help="run a planned child")
    _add_common(pr)
    pr.add_argument("--child", required=True)
    pr.add_argument("--resume", action="store_true")
    pr.set_defaults(func=_cmd_run)

    pm = sub.add_parser("promote", help="promote a child")
    _add_common(pm)
    pm.add_argument("--child", required=True)
    pm.add_argument("--who", default="unknown")
    pm.set_defaults(func=_cmd_promote)

    pro = sub.add_parser("rollback", help="rollback to parent")
    _add_common(pro)
    pro.add_argument("--child")
    pro.set_defaults(func=_cmd_rollback)

    pu = sub.add_parser("unlock", help="force unlock")
    pu.add_argument("--parent", required=True)
    pu.add_argument("--control-root")
    pu.add_argument("--force", action="store_true")
    pu.add_argument("--note", default="")
    pu.set_defaults(func=_cmd_unlock)


def _cmd_plan(args):
    batch_spec = None
    if getattr(args, "batch", None):
        bp = Path(args.batch)
        if bp.exists():
            batch_spec = bp
        else:
            batch_spec = {"batch_id": args.batch}
    heads = getattr(args, "heads", False)
    pool_parent = getattr(args, "pool_parent", True)
    from .child import plan_child
    child = plan_child(
        args.parent,
        batch_spec=batch_spec,
        rights=getattr(args, "rights", None),
        margins=getattr(args, "margins", None),
        reference=getattr(args, "reference", None),
        heads=heads,
        seed=getattr(args, "seed", 0),
        pool_parent=pool_parent,
        control_root=getattr(args, "control_root", None),
    )
    out = {"child_run_id": child.child_run_id, "status": child.status}
    if getattr(args, "json", False):
        print(json.dumps(out, sort_keys=True))
    else:
        print(f"planned child {child.child_run_id}")
    return 0


def _cmd_run(args):
    from .child import run_child
    child = run_child(args.parent, args.child, resume=getattr(args, "resume", False),
                      control_root=getattr(args, "control_root", None))
    out = {"child_run_id": child.child_run_id, "status": child.status}
    if getattr(args, "json", False):
        print(json.dumps(out, sort_keys=True))
    else:
        print(f"ran child {child.child_run_id}: {child.status}")
    return 0


def _cmd_promote(args):
    from .child import promote_child
    pd = promote_child(args.parent, args.child, who=getattr(args, "who", "unknown"),
                       control_root=getattr(args, "control_root", None))
    out = pd.to_dict()
    if getattr(args, "json", False):
        print(json.dumps(out, sort_keys=True))
    else:
        print(f"promote: {pd.decision}")
    return 0 if pd.passed else 2


def _cmd_rollback(args):
    from .child import rollback_child
    rollback_child(args.parent, child_id=getattr(args, "child", None),
                   control_root=getattr(args, "control_root", None))
    if getattr(args, "json", False):
        print(json.dumps({"rolled_back": True}, sort_keys=True))
    else:
        print("rolled back")
    return 0


def _cmd_unlock(args):
    from .control import control_root_for
    root = control_root_for(args.parent, getattr(args, "control_root", None))
    if not getattr(args, "force", False):
        print("unlock requires --force", file=sys.stderr)
        return 2
    from .lock import force_unlock
    force_unlock(root, audit_note=getattr(args, "note", ""))
    if getattr(args, "json", False):
        print(json.dumps({"unlocked": True}, sort_keys=True))
    else:
        print("unlocked")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if args_list and args_list[0] == "refine":
        args_list = args_list[1:]
    # Build a parser with the refine subcommands directly (for standalone use).
    ap = argparse.ArgumentParser(prog="rhan refine")
    sub = ap.add_subparsers(dest="refine_cmd", required=True)
    # Reuse register by creating a dummy parent parser.
    dummy = argparse.ArgumentParser()
    dsub = dummy.add_subparsers(dest="cmd", required=False)
    register(dsub)
    # Extract the 'refine' parser's subparsers action and clone subcommands.
    refine_parser = None
    for action in dsub._actions:
        if isinstance(action, argparse._SubParsersAction):
            refine_parser = action.choices.get("refine")
    if refine_parser is not None:
        # copy subparsers
        for name, sp in refine_parser._subparsers._group_actions[0].choices.items() if hasattr(refine_parser, "_subparsers") and refine_parser._subparsers else []:
            pass
    # Fallback: register directly
    _register_direct(sub)
    args = ap.parse_args(args_list)
    func = getattr(args, "func", None)
    if func is None:
        print("no command", file=sys.stderr)
        return 2
    try:
        return int(func(args))
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def _register_direct(sub):
    pp = sub.add_parser("plan")
    _add_common(pp)
    pp.add_argument("--batch")
    pp.add_argument("--rights", choices=["cleared", "research_only"])
    pp.add_argument("--margins")
    pp.add_argument("--reference")
    pp.add_argument("--set", action="append")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--heads", action="store_true")
    pp.add_argument("--pool-parent", dest="pool_parent", action="store_true", default=True)
    pp.add_argument("--no-pool-parent", dest="pool_parent", action="store_false")
    pp.set_defaults(func=_cmd_plan)
    pr = sub.add_parser("run")
    _add_common(pr)
    pr.add_argument("--child", required=True)
    pr.add_argument("--resume", action="store_true")
    pr.set_defaults(func=_cmd_run)
    pm = sub.add_parser("promote")
    _add_common(pm)
    pm.add_argument("--child", required=True)
    pm.add_argument("--who", default="unknown")
    pm.set_defaults(func=_cmd_promote)
    pro = sub.add_parser("rollback")
    _add_common(pro)
    pro.add_argument("--child")
    pro.set_defaults(func=_cmd_rollback)
    pu = sub.add_parser("unlock")
    pu.add_argument("--parent", required=True)
    pu.add_argument("--control-root")
    pu.add_argument("--force", action="store_true")
    pu.add_argument("--note", default="")
    pu.set_defaults(func=_cmd_unlock)
