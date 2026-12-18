from rhan.explain import explain_replay, render_markdown


def doc(decision="ACCEPT", flips=False, contra=False, unfam=False):
    names = ["a", "b", "c"]
    mk = lambda k, b, top, c=None, o=None: {"k": k, "belief": b, "top": top, "p_top": max(b), "spent": 0.5 * k, "contradiction": c, "open_set": o}
    steps = [mk(0, [0.5, 0.3, 0.2], "a"), mk(1, [0.2, 0.7, 0.1] if flips else [0.7, 0.2, 0.1], "b" if flips else "a", "CONFLICT" if contra else None,
                                              {"state": "UNFAMILIAR"} if unfam else None)]
    return {"title": "t", "classes": names, "steps": steps, "budget": 5, "scope": "development", "ledger": {"count": 4, "head": "ab" * 32},
            "final": {"decision": decision, "accepted_class": "a" if decision == "ACCEPT" else None, "reasons": ["why"] if decision != "ACCEPT" else []}}


def test_every_number_comes_from_the_replay_and_text_is_deterministic():
    d = doc()
    e1, e2 = explain_replay(d), explain_replay(d)
    assert e1 == e2 and e1["headline"] == "ACCEPT: a after 2 views"
    txt = " ".join(e1["paragraphs"])
    assert "70%" in txt and "50%" in txt and "4 entries" in txt and "not yet validated" in txt


def test_flags_surface_in_the_account():
    t = " ".join(explain_replay(doc("ABSTAIN", flips=True, contra=True, unfam=True))["paragraphs"])
    assert "changed at view 2" in t and "contradicted" in t and "unlike anything" in t and "declined to commit" in t and "why" in t
    assert render_markdown(doc()).startswith("# t")
