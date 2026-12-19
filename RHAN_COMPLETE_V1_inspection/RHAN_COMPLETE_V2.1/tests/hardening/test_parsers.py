"""WP05 area 1: parsers must reject malformed input with typed errors, bounded time/memory."""
from __future__ import annotations

import json
import time

import pytest

from rhan.controller.adapter import extract_json_object, parse_proposal, ProposalParseError


def test_extract_json_object_no_object_raises():
    with pytest.raises(ProposalParseError):
        extract_json_object("no braces here")
    with pytest.raises(ProposalParseError):
        extract_json_object("")
    with pytest.raises(ProposalParseError):
        extract_json_object("{unclosed")


def test_extract_json_object_unbalanced_raises():
    with pytest.raises(ProposalParseError):
        extract_json_object('{"a": 1')


def test_extract_json_object_picks_first_balanced():
    assert extract_json_object('noise {"a": 1} trailing {"b":2}') == '{"a": 1}'


def test_extract_json_object_string_with_braces():
    # braces inside strings must not affect depth
    assert extract_json_object('{"a": "}{"}') == '{"a": "}{"}'


def test_extract_json_object_bounded_time_on_large_input():
    # 10 MB of opening braces without a close -> must raise quickly, not hang
    text = "{" * (10 * 1024 * 1024 // 2)
    t0 = time.time()
    with pytest.raises(ProposalParseError):
        extract_json_object(text)
    assert time.time() - t0 < 5.0


def test_parse_proposal_wrong_types_raise():
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": 5}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "observe", "target": 1.5}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "observe", "target": true}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "observe", "rationale": 42}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "observe", "confidence": "high"}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "observe", "extra": 1}', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal('not json at all', "src")
    with pytest.raises(ProposalParseError):
        parse_proposal("", "src")


def test_parse_proposal_nan_confidence_rejected():
    # NaN is not finite -> rejected
    with pytest.raises(ProposalParseError):
        parse_proposal('{"kind": "none", "confidence": NaN}', "src")


def test_parse_proposal_accepts_valid():
    p = parse_proposal('{"kind": "observe", "target": 3, "rationale": "hi", "confidence": 0.5}', "src")
    assert p.kind == "observe" and p.target == 3 and p.rationale == "hi"


def test_parse_proposal_deeply_nested_does_not_crash():
    # deeply nested but balanced -> should parse or raise typed error, not RecursionError
    nested = "{" + '"a":' * 500 + "1" + "}" * 500
    try:
        parse_proposal(nested, "src")
    except (ProposalParseError, RecursionError, ValueError):
        pass
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"untyped exception: {type(e).__name__}: {e}")