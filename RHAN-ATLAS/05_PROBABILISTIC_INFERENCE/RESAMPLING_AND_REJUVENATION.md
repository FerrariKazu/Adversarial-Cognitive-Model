# Resampling and Rejuvenation

**Status:** NORMATIVE · **Version:** 1.1

## 1. Resampling

- **When:** after the complete epoch evidence batch has been incorporated and
  weights have been normalized once.
- **Trigger:** `ESS = 1 / Σ_k (w^{(k)})² < 0.5 × N_retained` (strictly less than
  256 for the initial profile).
- **Method:** systematic resampling with one uniform draw
  `u ~ U(0, 1/N_retained)` from the `resampling_uniform` RNG stream.
- **How often:** at most once per epoch, never between factors and never between
  assignment candidates.
- **Effect:** weights become uniform; ancestry ids are preserved; the particle
  count remains 512.
- **Audit:** pre/post ESS, the draw, the RNG stream, and the parent index map are
  recorded.

If `ESS >= 256`, no resampling occurs and the 512 candidates are retained
unchanged. `ESS` must lie in `[1, N]` for normalized weights; a value outside that
interval is `NUMERICAL`, not a resampling trigger. `ESS <= 1 + 1e-9` or all
weights `-inf` is `PARTICLE_DEPLETION`.

## 2. Rejuvenation trigger

Two MH sweeps run **iff both** conditions hold:

1. the lag is full (`t - L + 1 >= 1` and the window spans `L` epochs);
2. the epoch resampled in step 1 of this document.

Otherwise rejuvenation is skipped, with one of:

```
MH_SKIPPED_NO_RESAMPLE
MH_SKIPPED_LAG_NOT_FULL
```

Rejuvenation runs after resampling and before the boundary checkpoint / lag
advance. It is not run after every epoch, and it is not run merely because the
lag is full. It never creates a new observation, assignment, or factor.

## 3. Proposal mixture

Two sweeps per rejuvenation event. Each sweep chooses one move per selected
particle:

- with probability `0.7`: **single reassignment** of one detection at one lag
  epoch to a feasible destination (another entity, its birth slot, or its clutter
  slot), respecting one-to-one entity use and private birth/clutter slots;
- with probability `0.3`: **destination swap** of two detections in the same
  exposure, valid only when both destinations are feasible and the swap preserves
  one-to-one constraints.

The proposal is symmetric for a swap and non-symmetric for a reassignment because
the number of feasible destinations can differ. The acceptance ratio below uses
the full proposal set, not only the chosen move.

## 4. Proposal probability

For a particle `p`, let `F(p)` be the set of feasible moves and `m(p)=p'` the
destination state produced by move `m`:

```
q(p -> p') = Σ_{m ∈ F(p) : m(p)=p'} q(m | p)
```

Moves that produce the same destination are summed. Using only the probability of
the selected move is a bug: it breaks detailed balance when multiple moves lead
to the same state.

## 5. Acceptance

```
α = min(1, [π(p') q(p' -> p)] / [π(p) q(p -> p')])
```

`π` is the approximate target density of the lag state given the factors already
applied, replaying only the affected lag. It is not the full posterior and must
not be described as one. A rejected move leaves the particle unchanged.

## 6. Guarantees and limits

- Two sweeps are a mixing heuristic, not a convergence guarantee.
- Acceptance rates below `0.1` or above `0.9` are logged as a mixing warning.
- `unique_discrete_histories / N_retained < 0.05` sets
  `diversity_status=LOW_DIVERSITY`. It does **not** set
  `PARTICLE_DEPLETION`; depletion is reserved for effective-sample collapse.
- Low diversity forces abstention or an explicit limitation in any decision that
  relies on a confident posterior. No fabricated diversity is introduced.
- MH moves never add evidence and never change the applied-factor ledger.

## 7. Ordering summary

```
normalize weights
  -> compute ESS
  -> optional systematic resample (once)
  -> optional MH (two sweeps; only if resampled AND lag full)
  -> optional boundary checkpoint (if lag full)
  -> lag advance
  -> smoothing over retained lag
```

No step may be moved across the boundary checkpoint: the checkpoint must be the
forward filtering posterior after the epoch's resampling/MH, before old epochs are
dropped.
