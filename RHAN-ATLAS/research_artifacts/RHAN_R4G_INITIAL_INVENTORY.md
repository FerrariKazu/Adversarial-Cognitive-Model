# RHAN-ATLAS R4g Initial Inventory

Generated: 2026-12-03T03:17:53Z

## Repository

- Branch `rhan-exp` at `92dc07ca5a14`
- HEAD subject: Add Stage 0B authorization-gate correction and tests
- Historical R4b/R4c/R4d/R4f artifacts are left untouched.

## Compute

- GPU: NVIDIA GeForce RTX 4060 (8.59 GB VRAM)
- System RAM: 8.3 GB; disk free: 809.1 GB
- Python 3.10.12, torch 2.9.1+cu128

## Populations

| partition | sequences | frames | masks |
|---|---|---|---|
| train | 100 | 800 | 792 |
| dev_select | 50 | 400 | 400 |
| dev_ms | 46 | 368 | 368 |
| independent | 45 | 360 | 360 |

## Masks

CO3D `masks/frameXXXXXX.png` are full-resolution **soft foreground masks** (254 = object, 0 = background, antialiased boundary) for the single object of a sequence. They are not multi-instance panoptic annotations.

## Missing before R4g

- No materialised object masks existed before R4g (R4b/R4c/R4d/R4f used crop footprints only)
- No instance-panoptic multi-object annotations in CO3D (one foreground object per sequence)
- No retrieval endpoint or semantic probe in prior R4 tracks
