"""Phase 1 (D-050): prompt versions, thinking switch, enriched audit, behaviour report."""
import json
from pathlib import Path

import pytest

from rhan.controller import (GuardedController, ScriptedModel, TextPromptController, render_prompt, summarize_audit)
from rhan.controller import adapter as A
from rhan.controller.report import summarize_records
from rhan.ledger import EventLog
from test_w6_controller import mkinp



def test_prompt_versions_differ_and_unknown_is_rejected():
    inp = mkinp()
    p1, p2 = render_prompt(inp), render_prompt(inp, "v2")
    assert p1 == render_prompt(inp, "v1") and p1 != p2
    assert "Decision contract" in p2 and "Decision contract" not in p1
    assert "<DATA>" in p2 and p2.rstrip().endswith("JSON:")
    with pytest.raises(ValueError):
        render_prompt(inp, "v3")
    with pytest.raises(ValueError):
        TextPromptController(ScriptedModel(["{}"]), prompt_version="nope")


def test_v1_prompt_is_frozen():
    """sha256 of the V1.4 system prompt: the recorded Granite failure (0 stops in 1,237 proposals) is reproducible only while this text is unchanged."""
    import hashlib
    assert hashlib.sha256(A.SYSTEM.encode()).hexdigest() == "bc23f9a90469b1f704de9aa586e2691306a4dc4a0f9ac5ecd322c4e7da94b537"


def test_trace_and_audit_record_version_and_state(tmp_path):
    log = EventLog(path=tmp_path / "a.jsonl", log_id="t")
    good = json.dumps({"kind": "observe", "target": 0, "rationale": "x"})
    g = GuardedController(TextPromptController(ScriptedModel([good]), prompt_version="v2"), log=log)
    d = g.decide(mkinp(decision="ABSTAIN"))
    assert d.primary.trace["prompt_version"] == "v2"
    body = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])["body"]
    assert body["prompt_version"] == "v2"
    st = body["state"]
    assert st["decision"] == "ABSTAIN" and st["n_candidates"] == 3 and {"n_eff", "remaining_cost", "remaining_steps", "step"} <= set(st)
    s = summarize_audit(tmp_path / "a.jsonl")
    assert s["decisions"] == 1 and s["stop_proposal_rate"] == 0.0 and s["prompt_versions"] == {"v2": 1}


def test_ignored_accept_rate_counts_observe_proposals_in_accept_states(tmp_path):
    log = EventLog(path=tmp_path / "a.jsonl", log_id="t")
    obs = json.dumps({"kind": "observe", "target": 0, "rationale": "x"})
    stop = json.dumps({"kind": "stop", "target": None, "rationale": "enough"})
    g = GuardedController(TextPromptController(ScriptedModel([obs, stop])), log=log)
    g.decide(mkinp(decision="ACCEPT"))          # model keeps observing although the engine accepts: an ignored ACCEPT
    g.decide(mkinp(decision="ACCEPT"))          # model stops
    s = summarize_audit(tmp_path / "a.jsonl")
    assert s["accept_states_seen"] == 2 and s["ignored_accept_rate"] == 0.5 and s["stop_proposal_rate"] == 0.5


def test_report_on_a_v1_style_audit_without_state(tmp_path):
    # A V1-style audit log: 40 observe proposals, no state block.  The rates are None, not zero.
    path = tmp_path / "audit.jsonl"
    rows = [{"body": {"event": "controller_decision", "episode": f"seq/{i // 4}",
                       "chosen": {"kind": "observe", "source": "model:test-model@rev", "target": i % 3},
                       "primary": {"kind": "observe", "source": "model:test-model@rev", "target": i % 3},
                       "fallback_used": False, "circuit_open": False, "reason": ""}}
            for i in range(40)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s = summarize_audit(path)
    assert s["decisions"] == 40 and s["primary_proposals_by_kind"] == {"observe": 40} and s["stop_proposal_rate"] == 0.0
    assert s["ignored_accept_rate"] is None and s["accept_states_seen"] is None          # V1 audit files carry no state block: unknown, not zero


def test_report_handles_null_primary_and_truncation():
    rows = [{"chosen": {"kind": "stop", "source": "deterministic-v1", "target": None}, "primary": None, "episode": "e", "fallback_used": True,
             "reason": "parse-error: unbalanced JSON object in the model output; the output began: '{'", "circuit_open": False}]
    s = summarize_records(rows)
    assert s["parse_errors"] == 1 and s["truncated_replies"] == 1 and s["fallback_used"] == 1 and s["stop_proposal_rate"] is None


def test_truncated_reply_error_names_max_new_tokens():
    cut = '{"kind": "observe", "target": 1, "rationale": "Candidate 1 has higher gain_per_cost compared to candidate 2 and'
    c = TextPromptController(ScriptedModel([cut]), max_new_tokens=160)
    from rhan.core.errors import ProposalParseError
    with pytest.raises(ProposalParseError, match="max_new_tokens=160"):
        c.propose(mkinp())


class _Tok:
    chat_template = "x"

    def __init__(self):
        self.kw = None

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        self.kw = kw
        return "<chat>" + msgs[0]["content"]


def _adapter(enable_thinking):
    a = A.HFCausalLMAdapter.__new__(A.HFCausalLMAdapter)      # no weights here: exercise only the template path
    a.use_chat_template, a.json_prefill, a.enable_thinking, a.tok = True, True, enable_thinking, _Tok()
    return a


def test_enable_thinking_is_passed_only_when_set():
    a = _adapter(None); a._render("p"); assert a.tok.kw == {}
    a = _adapter(False); text = a._render("p"); assert a.tok.kw == {"enable_thinking": False} and text.endswith('{"kind": "')


def test_controller_config_fields_and_validation():
    from rhan.core.errors import ConfigError
    from rhan.orchestration.configs import ControllerConfig
    c = ControllerConfig.from_dict({"prompt_version": "v2", "enable_thinking": False, "max_new_tokens": 200})
    assert c.prompt_version == "v2" and c.enable_thinking is False
    assert ControllerConfig().prompt_version == "v1" and ControllerConfig().max_new_tokens == 160      # V1 defaults unchanged
    with pytest.raises(ConfigError):
        ControllerConfig.from_dict({"prompt_version": "v9"})


def test_pinned_revisions_are_full_commit_hashes():
    import re
    from rhan.controller.models import MODELS
    for m in (MODELS.values() if isinstance(MODELS, dict) else MODELS):
        if m.verified:
            assert re.fullmatch(r"[0-9a-f]{40}", m.revision), (m.key if hasattr(m, "key") else m, m.revision)


# ---------------------------------------------------------------- D-300: enforced-stop arm (exploratory)
def test_enforced_stop_stops_at_accept_without_calling_the_model(tmp_path):
    from rhan.controller import EnforcedStopController
    calls = []

    class Spy(ScriptedModel):
        def generate(self, prompt, **kw):
            calls.append(prompt)
            return super().generate(prompt, **kw)
    obs = json.dumps({"kind": "observe", "target": 0, "rationale": "x"})
    log = EventLog(path=tmp_path / "a.jsonl", log_id="t")
    g = GuardedController(EnforcedStopController(TextPromptController(Spy([obs]), prompt_version="v2")), log=log)
    d = g.decide(mkinp(decision="ACCEPT"))
    assert d.proposal.kind == "stop" and not d.fallback_used and not calls
    d = g.decide(mkinp(decision="ABSTAIN"))                       # not accepted: the model picks the view
    assert d.proposal.kind == "observe" and len(calls) == 1 and not d.fallback_used
    s = summarize_audit(tmp_path / "a.jsonl")
    assert s["prompt_versions"] == {"v2+enforced-stop": 2} and s["ignored_accept_rate"] == 0.0 and s["stop_proposal_rate"] == 0.5


def test_enforced_stop_config_is_validated_and_keeps_default_identity():
    from rhan.orchestration.configs import ControllerConfig
    from rhan.core.errors import ConfigError
    base = ControllerConfig()
    assert base.stop_rule == "model"
    assert "stop_rule" not in base.identity_dict()                 # default: the run identity (and resumability of earlier runs) is unchanged
    enforced = base.with_overrides(stop_rule="enforced")
    assert enforced.identity_dict()["stop_rule"] == "enforced" and enforced.identity_hash() != base.identity_hash()
    with pytest.raises(ConfigError):
        base.with_overrides(stop_rule="always")
