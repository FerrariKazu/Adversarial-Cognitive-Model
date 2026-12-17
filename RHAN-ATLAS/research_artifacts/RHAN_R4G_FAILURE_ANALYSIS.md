# RHAN-ATLAS R4g Failure Analysis

Decision: **NO_CANDIDATE**

## Component-level outcome

- **B2_semantic**: mean independent delta mAP -0.1429; per-seed CI lows ['-0.1811', '-0.1829', '-0.1910']; multi-view>single-view False.
- **B3_instance**: mean independent delta mAP -0.1579; per-seed CI lows ['-0.2069', '-0.2033', '-0.1917']; multi-view>single-view False.
- **B4_copypaste**: mean independent delta mAP -0.0755; per-seed CI lows ['-0.1274', '-0.0826', '-0.1221']; multi-view>single-view False.

## Component evidence

- Copy-paste (B4 minus B3, seed 20261210): delta mAP +0.0763, 95% CI [+0.0334, +0.1213].
- Copy-paste (B4 minus B3, seed 20261211): delta mAP +0.1088, 95% CI [+0.0636, +0.1562].
- Copy-paste (B4 minus B3, seed 20261212): delta mAP +0.0618, 95% CI [+0.0122, +0.1135].

## Diagnosed failure modes

- No learned variant produced a positive, CI-supported independent advantage over frozen DINOv2. The object aggregator re-weights evidence but does not add information beyond the frozen teacher.
- Representation collapse: B2_semantic, B3_instance retain effective rank < 8 of 256 despite SIGReg; the anti-collapse weight (0.5) is too weak relative to the alignment term.
- Copy-paste is the one mechanism that materially helps (+0.06 to +0.11 mAP over B3, all CIs > 0), but it starts from a collapsed B3 and still loses 0.05-0.13 mAP to frozen DINOv2.
- The retrieval endpoint is near its ceiling for frozen DINOv2 (mAP 0.951, R@1 0.989); this limits headroom but does not explain a 0.08-0.16 mAP deficit.
- Multi-view aggregation did not reliably beat the single global view, indicating that the added views are largely redundant for this 10-category retrieval task.
- Semantic balanced accuracy degraded for at least one variant; instance alignment traded away category information.
- The three-view local crops often cover the same object at different scales; the mask-weighted mean therefore has limited complementary signal to exploit, matching the CAFE redundancy concern.
- Copy-paste (B4) is the only variant that creates genuinely new instance combinations; its effect is reported relative to B3 and is not assumed beneficial.

## Unresolved / unverified

- FactorCL-inspired shared/private factorization was not run because Phase 1 did not establish a retrieval advantage (protocol section 9).
- CAFE-inspired correlation-aware fusion was not run for the same reason.
- B1 could not be evaluated on the independent population (no matched glimpse cache).
