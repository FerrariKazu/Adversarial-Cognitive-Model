# System Identity

**Status:** NORMATIVE · **Version:** 1.0 · **Owner:** Architecture

RHAN (Reliable Adaptive Visual Perception) is a single integrated perception
system. Its computational identity is an adaptive perceiver that maintains an
explicit, versioned, probabilistic representation of the world, updates that
representation from typed perceptual measurements with provenance and dependence,
and uses it for prediction, decisions, active sensing, and bounded computation.

RHAN is **not**:
- a neural network that emits a label per image;
- a recurrent evidence accumulator with attention weights used as evidence weights;
- a multi-view averaging ensemble;
- a generative image model;
- an end-to-end differentiable filter.

## Frozen commitments

1. Neural encoders produce measurements, representations, and factor likelihoods.
2. A structured probabilistic inference engine owns the authoritative posterior.
3. The inference architecture is the Fixed-Lag Rao-Blackwellized Multi-Hypothesis
   Particle Filter (FL-RBPF).
4. Discrete identity/existence is carried by particles; continuous geometry and
   motion are carried by per-particle, per-entity square-root UKFs; categorical
   attributes are carried as per-particle categorical posteriors.
5. Evidence is proposition-scoped; there is no universal scalar "support" weight.
6. Missing provenance and unknown dependence remain explicit unknowns.
7. The initial profile is one fixed RGB camera, image-plane geometry, 512 particles,
   a 30-epoch lag capped at two seconds, single-camera association, and a bounded
   inference budget.

## What "adaptive" means here

Adaptive refers to two separated mechanisms: (a) **sensing** actions that create a
genuinely new observation, and (b) **computation** actions that re-process existing
observations. A computation action never creates independent evidence.

## Identity of the project name

The project name RHAN is retained. "ATLAS" names this engineering blueprint
(Architecture, Theory, Learning, Audit & Systems), not a second system.
