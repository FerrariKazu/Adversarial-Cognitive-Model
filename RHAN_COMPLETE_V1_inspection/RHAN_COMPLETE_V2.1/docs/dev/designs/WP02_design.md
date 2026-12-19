# WP02 design - Conversation layer (D-120..129)

Status: DESIGN-FIRST. Awaiting "design approved" before implementation.

## Goal
RHAN talks to a user. A small language model PRESENTS what RHAN already knows; it adds nothing to the evidence. The conversation is a presentation layer on top of replay facts. The model never sees raw images and never writes to the ledger.

## Public API

### rhan/converse/facts.py
- `Facts` (frozen dataclass): decision, accepted_class (Optional[str]), top_class (str), belief (Dict[str,float]), n_eff (float), contradiction_views (List[int], 1-based), unfamiliar_views (List[int]), unfamiliar_part (bool), views_taken (int), spent (float), budget (Optional[float]), abstain_reasons (List[str]), ledger_head (str), ledger_count (int), class_names (List[str]), source_doc (Optional[dict]).
- `build_facts(source) -> Facts`: accepts a replay doc (dict) or a Session. Detects Session by attribute `snapshot` + `system`.

### rhan/converse/checker.py
- `CheckResult` (dataclass): ok (bool), violations (List[str]).
- `check_reply(text, facts) -> CheckResult`.

### rhan/converse/models.py
- `ChatModel` (Protocol): `generate(messages, max_new_tokens) -> str`.
- `ScriptedChatModel(outputs, name="scripted")`.
- `HFChatAdapter(model_id, revision, ...)`.
- `LlamaCppChatAdapter(...)` (lazy).
- `CHAT_MODELS: Dict[str, ChatModelSpec]` registry (Qwen floor, SmolLM2, Nanbeige GGUF).

### rhan/converse/session.py
- `ConversationSession(facts, model=None)`.
- `ask(question) -> Turn`.
- `history` property (display only).
- `Turn(text, grounded, violations, used_fallback)`.

### rhan/converse/cli.py
- `main(argv=None) -> int`.
- `python -m rhan.converse <replay.json> [--model KEY] [--ask "..."] [--json]`.

## Facts pack
Built deterministically from a replay doc / Session: decision, top class, belief (class -> probability), n_eff, contradictions, unfamiliar-part flag, views taken with reasons, abstain reasons, ledger head. The model never sees raw images.

## Grounding checker (deterministic code)
- Every number in the reply must match a fact (within display rounding). Violation: "invented number: X".
- Every quoted single-token class/part name must belong to the belief's class list. Violation: "unknown class/part name: X".
- No claim of certainty stronger than the decision state (e.g. "definitely" when decision is ABSTAIN). Violation: "overconfident wording".
- A failed check -> reply replaced by template explanation from facts, turn marked grounded=False with reason (violations).

## Intents
Allowed: what do you see / why this decision / what would change your mind / what should I do next / what does this term mean. Anything else -> fixed polite scope message.

## User text untrusted
User text never changes the facts pack, system rules, or checker. Prompt-injection strings tested. Chat history kept for display only; never fed back as facts.

## Model adapters
All behind ChatModel. ScriptedChatModel (tests), HFChatAdapter (transformers; pinned full revision; no trust_remote_code), LlamaCppChatAdapter (GGUF via optional llama-cpp-python; lazy import; DependencyUnavailable if absent). Registry entries as in brief. Nanbeige thinking off by default; strip reasoning with strip_reasoning.

## Tests (write first)
- grounded reply passes
- invented number -> fallback
- invented class -> fallback
- overconfident wording under ABSTAIN -> fallback
- injection cannot change facts or produce ledger record
- scripted model empty/garbage/very long -> fallback
- deterministic with scripted model
- no network
- token sentinel never in output
- works with checker alone (no model)
- Windows-safe CLI I/O (utf-8)

## Risks
- Number extraction false positives: mitigated by allowing display-rounded variants.
- Intent classification ambiguity: keyword-based, documented.
- HF adapter unexercised against real weights (no network): documented.

## Open questions
- Whether fallback template should call explain_replay when source_doc present: yes, use it when available.
- Whether ConversationSession should accept model=None: yes, returns template fallback.
## Review changes (Claude, 2026-12-19)
1. DECISION-CONSISTENCY: reply must not state a decision other than facts.decision; fixed synonym map; violation "wrong decision".
2. Facts carry reliability, scope, preregistration_status. Replies with a number or decision must include CAVEAT_TEMPLATE when reliability is UNVALIDATED; checker verifies. Never "calibrated"/"certified" unless facts say so.
3. "What should I do next" uses fixed table decision -> suggested plant action (ACCEPT pass, REQUEST_EVIDENCE take next view, REVISE re-inspect, ABSTAIN hand to human); phrased as suggestion; RHAN never actuates.
4. Class-name check does not rely on quotes: deny-pattern for snake_case / Capitalised multi-token / quoted/backticked tokens; case-fold check against class_names.
5. Digits normalised (Arabic-Indic, full-width) before extraction; English supported now.
6. Output caps: max length, no URLs, no markdown links, no code blocks; otherwise fallback.
7. "Talk better" eval: 30 questions x replay docs for 5 decisions, per model, reporting grounded-rate, fallback-rate, mean length. Deterministic decoding. No model "recommended" without numbers.
8. Retained: user text untrusted, history display-only, ScriptedChatModel, no network in tests, pinned revisions, no trust_remote_code.
