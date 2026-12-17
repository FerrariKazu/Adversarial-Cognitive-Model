# MULMON_M3B_LITERATURE_TRANSFER

## FactorCL (shared and view-specific information)

- Original assumption: multi-view data has shared and view-specific components; encoders/fusion should separate them.
- Match with MulMON: MulMON's view-conditioned decoder separates rendering (view-specific) from slot content, but no shared/view-specific decomposition is explicitly learned or measured.
- Adaptation needed: add explicit shared/view-specific latent factors and measure their contribution; not implemented in M3-B.

## CAFE (correlation-aware fusion)

- Original assumption: correlated views should be fused with awareness of inter-view correlations rather than concatenated/sequential updates.
- Match with MulMON: MulMON refines a single latent state sequentially; it does not fuse correlated views in one step or model view correlations explicitly.
- Adaptation needed: correlation-aware aggregation module replacing or augmenting sequential refinement; not implemented in M3-B.

## Object-centric LeJEPA (preserve object/instance information)

- Original assumption: object-centric representations should preserve instance distinctions via regularization/latent prediction.
- Match with MulMON: slots are not explicitly regularized for instance distinctness beyond reconstruction; permutation ambiguity remains.
- Adaptation needed: instance-preserving regularizer and stable slot identity tracking; not implemented in M3-B.

## Conclusion

These methods are assessed for applicability only. None is implemented in M3-B. They remain candidates for future work if semantic complementarity and slot identity need strengthening.
