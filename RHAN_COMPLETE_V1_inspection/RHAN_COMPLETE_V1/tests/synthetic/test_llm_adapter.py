"""The text path between a language model and the guarded controller: chat templating, reasoning blocks, and a rejection that says what the model wrote.

No real model is involved (``transformers`` is not needed): the adapter's rendering is exercised with a stand-in tokenizer, and the guard with scripted outputs.
"""
from __future__ import annotations

import json
import types

import pytest

from rhan.controller.adapter import HFCausalLMAdapter, ScriptedModel, TextPromptController, parse_proposal, strip_reasoning
from rhan.core.errors import ProposalParseError

GOOD = json.dumps({"kind": "observe", "target": 2, "rationale": "most informative"})


def test_a_thinking_block_before_the_answer_is_ignored():
    p = parse_proposal(f"<think>Let me consider {{the options}} carefully.</think>\n{GOOD}", "m")
    assert p.kind == "observe" and p.target == 2


def test_several_and_multiline_thinking_blocks_are_removed():
    assert strip_reasoning("<think>a\nb</think>x<THINK>c</THINK>y").strip() == "xy"


def test_a_thinking_block_that_never_closes_is_reported_as_out_of_tokens_not_parsed():
    with pytest.raises(ProposalParseError, match="still thinking"):
        parse_proposal('<think>I should look at view 3 because {"kind": "observe", "target": 3', "m")


def test_text_without_thinking_is_untouched():
    assert strip_reasoning(GOOD) == GOOD


def test_a_rejected_reply_says_how_it_began():
    c = TextPromptController(ScriptedModel(["Sure! I would suggest looking at the next view, which is..."]))
    with pytest.raises(ProposalParseError) as e:
        c.propose(_input())
    assert "no JSON object" in str(e.value) and "Sure! I would suggest" in str(e.value)


def _input():
    from test_w6_controller import mkinp
    return mkinp()


class _Tok:
    def __init__(self, template):
        self.chat_template = template
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append((messages, tokenize, add_generation_prompt))
        return "<|user|>" + messages[0]["content"] + "<|assistant|>"


def _adapter(template, use=True):
    a = HFCausalLMAdapter.__new__(HFCausalLMAdapter)            # no transformers needed to check how the prompt is rendered
    a.tok, a.use_chat_template = _Tok(template), use
    return a


def test_an_instruction_model_gets_its_chat_format():
    a = _adapter("{{ jinja }}")
    a.json_prefill = False
    assert a._templated() and a._render("PROMPT") == "<|user|>PROMPT<|assistant|>"
    assert a.tok.calls == [([{"role": "user", "content": "PROMPT"}], False, True)]


def test_a_base_model_or_an_explicit_opt_out_gets_the_plain_prompt():
    assert _adapter(None)._render("PROMPT") == "PROMPT"
    assert _adapter("{{ jinja }}", use=False)._render("PROMPT") == "PROMPT"


def test_the_models_turn_starts_with_a_json_prefix_and_the_reply_is_whole_again():
    a = _adapter("{{ jinja }}")
    a.json_prefill = True
    assert a._render("P").endswith('<|assistant|>{"kind": "')
    parsed = parse_proposal(a._prefill() + 'observe", "target": 1, "rationale": "x"}', "m")        # what generate() returns: prefix + continuation
    assert parsed.kind == "observe" and parsed.target == 1


def test_no_prefill_without_a_template_or_when_switched_off():
    assert _adapter(None)._prefill() == ""
    a = _adapter("{{ jinja }}"); a.json_prefill = False
    assert a._prefill() == "" and a._render("P").endswith("<|assistant|>")


def test_a_long_rejected_reply_shows_its_end_too():
    c = TextPromptController(ScriptedModel(["We need to think. " * 40 + "so the answer is: observe view two"]))
    with pytest.raises(ProposalParseError) as e:
        c.propose(_input())
    assert "began" in str(e.value) and "ended" in str(e.value) and "view two" in str(e.value)
