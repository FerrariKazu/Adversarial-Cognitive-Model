"""Pinned local-model entries for the G8 controller runs.

A real model needs a pinned revision (a commit hash): ``HFCausalLMAdapter`` refuses to load without one.  Entries marked ``verified=False`` carry a
repo id that was written from a paper/blog, not checked against the hub from this build environment (no hub access here): pin the revision yourself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class LocalModelSpec:
    key: str
    repo_id: str
    revision: str                       # "" = not pinned: the run refuses to start until you pin one
    prompt_version: str = "v2"
    enable_thinking: Optional[bool] = None
    max_new_tokens: int = 160
    verified: bool = True
    note: str = ""


MODELS: Dict[str, LocalModelSpec] = {m.key: m for m in (
    LocalModelSpec("granite-4.2-3b", "ibm-granite/granite-4.2-3b", "e459acceac81e5fe67c07d9cfc72329a332e7eb1", max_new_tokens=200,
                   note="v4 run, prompt v1: 0 stop proposals in 1,237 (see scripts/controller_audit_report.py)"),
    LocalModelSpec("smollm3-3b", "HuggingFaceTB/SmolLM3-3B", "a07cc9a04f16550a088caea529712d1d335b0ac1", max_new_tokens=200),
    LocalModelSpec("nanbeige4.3-3b", "Nanbeige/Nanbeige4.3-3B", "", enable_thinking=False, max_new_tokens=200, verified=False,
                   note="thinking is ON by default in its chat template: non-thinking is requested here; repo id and revision are UNVERIFIED, pin a revision"),
)}
