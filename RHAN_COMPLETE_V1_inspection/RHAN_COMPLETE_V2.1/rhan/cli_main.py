"""Entry point for the ``rhan`` console script and ``python -m rhan`` (WP04).

Dispatches to the existing ``rhan.orchestration.cli`` subcommands and adds
``doctor``, ``version`` and ``licenses`` (the latter two are placeholders).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from rhan import __version__
from rhan.orchestration import cli as _cli


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise RuntimeError("no subparsers found")


def build_parser() -> argparse.ArgumentParser:
    ap = _cli.build_parser()
    sub = _subparsers(ap)
    # doctor
    p = sub.add_parser("doctor", help="check the environment and installed components")
    p.add_argument("--json", action="store_true")
    p.add_argument("--self-check", action="store_true", dest="self_check")
    p.add_argument("--network", action="store_true")
    p.set_defaults(func=_cmd_doctor)
    # version
    p = sub.add_parser("version", help="print the rhan version")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_version)
    # licenses
    p = sub.add_parser("licenses", help="informational licence audit (placeholder)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--active", action="store_true")
    p.add_argument("--config", help="run config file")
    p.add_argument("--run", "--run-dir", dest="run_dir", help="run directory")
    p.add_argument("--profile", default="research")
    p.set_defaults(func=_cmd_licenses)
    return ap


def _cmd_doctor(args: argparse.Namespace) -> int:
    from rhan.diagnostics.doctor import run_doctor, render_table
    payload = run_doctor(self_check=getattr(args, "self_check", False),
                         network=getattr(args, "network", False))
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(render_table(payload))
    return int(payload["exit_code"])


def _cmd_version(args: argparse.Namespace) -> int:
    if getattr(args, "json", False):
        print(json.dumps({"version": __version__}))
    else:
        print("rhan %s" % __version__)
    return 0


def _cmd_licenses(args: argparse.Namespace) -> int:
    msg = ("Informational audit. Not legal advice and not a certification. "
           "Licence registry not yet implemented (placeholder).")
    if getattr(args, "json", False):
        print(json.dumps({"status": "placeholder", "message": msg, "components": []}))
    else:
        print(msg)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt as e:
        print(f"INTERRUPTED: {e or 'keyboard interrupt'}", file=sys.stderr)
        return 130
    except Exception as e:
        # mirror cli.main handling for the common typed errors
        from rhan.core.errors import RHANError, ConfigError, StageBlocked, GateError
        if isinstance(e, (ConfigError, StageBlocked, GateError)):
            print(f"BLOCKED: {e}", file=sys.stderr)
            return 2
        if isinstance(e, RHANError):
            print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
