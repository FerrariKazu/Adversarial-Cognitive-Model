"""Near-duplicate audit blocking (H-2) — pure, dependency-free primitives.

This module is planning/specification support only. It does **not** run the audit, read
images, or issue verdicts. It encodes the corrected blocking rule so that its recall
properties can be tested without an image corpus.

Standard DCT pHash excludes the DC coefficient (illumination invariance), so an 8x8
block minus DC is 63 bits, not 64. The earlier "64-bit" label in the specification was
an error; this module treats the hash as 63 bits throughout.

Blocking guarantee
------------------
The review threshold covers Hamming distances 0..8 (confirm <= 4, review 5..8). To
guarantee that *every* pair within that threshold reaches the exact Hamming comparison,
the 63-bit hash is split into 9 bands of 7 bits. By the pigeonhole principle, any two
63-bit strings whose Hamming distance is d <= 8 must agree in at least one of the 9
bands exactly (8 < 9), so they share a band and survive blocking. A pair may survive
blocking with a much larger distance (up to 63); blocking is a recall device, never a
decision.

The previous 4-band design only guaranteed recall for d <= 3 and could silently drop
pairs with d in 4..8, which is exactly the review band. That is corrected here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PHASH_BITS = 63
PHASH_BANDS = 9
PHASH_BAND_WIDTH = 7  # 9 * 7 == 63
assert PHASH_BANDS * PHASH_BAND_WIDTH == PHASH_BITS

# Hamming-distance thresholds (provisional, pending H-2a freeze).
CONFIRM_HAMMING = 4  # pHash <= 4 : near-identical (re-encode, crop, resize)
REVIEW_HAMMING_LOW = 5
REVIEW_HAMMING_HIGH = 8  # pHash 5..8 : geometric review band
# pHash >= 9 : not flagged by pHash alone

PHASH_MASK = (1 << PHASH_BITS) - 1


def validate_hash(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("pHash value must be an int")
    if value < 0 or value > PHASH_MASK:
        raise ValueError(f"pHash value must fit in {PHASH_BITS} bits")
    return value


def band_values(hash_value: int) -> tuple[int, ...]:
    """Return the 9 band values (each 0..127) covering the 63 bits, low to high."""
    h = validate_hash(hash_value)
    return tuple((h >> (i * PHASH_BAND_WIDTH)) & ((1 << PHASH_BAND_WIDTH) - 1) for i in range(PHASH_BANDS))


def blocking_survives(hash_a: int, hash_b: int) -> bool:
    """True iff the two hashes share at least one 7-bit band exactly.

    Guarantees recall for every pair with Hamming distance <= PHASH_BANDS - 1 (= 8).
    """
    a = band_values(hash_a)
    b = band_values(hash_b)
    return any(x == y for x, y in zip(a, b))


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return bin(validate_hash(hash_a) ^ validate_hash(hash_b)).count("1")


def phash_classification(distance: int) -> Literal["confirm", "review", "clear"]:
    """Map a pHash Hamming distance to its review role.

    confirm : <= 4  -> flagged regardless of geometry (re-encode / crop / resize)
    review  : 5..8  -> enters stage C; geometry decides whether it is flagged
    clear   : >= 9  -> not flagged by pHash
    """
    if isinstance(distance, bool) or not isinstance(distance, int) or distance < 0:
        raise ValueError("distance must be a non-negative int")
    if distance <= CONFIRM_HAMMING:
        return "confirm"
    if distance <= REVIEW_HAMMING_HIGH:
        return "review"
    return "clear"


@dataclass(frozen=True)
class NearDuplicateFrameVerdict:
    """Per-frame decision inputs/outputs for the H-2 rule (no verdict issued here)."""

    phash_distance: int
    cosine: float
    stage_c_inliers: int | None = None
    stage_c_inlier_ratio: float | None = None

    def phash_role(self) -> Literal["confirm", "review", "clear"]:
        return phash_classification(self.phash_distance)

    def cosine_role(self) -> Literal["confirm", "review", "clear"]:
        if not isinstance(self.cosine, (int, float)) or isinstance(self.cosine, bool):
            raise ValueError("cosine must be a number")
        c = float(self.cosine)
        if c >= 0.95:
            return "confirm"
        if c >= 0.90:
            return "review"
        return "clear"

    def stage_c_confirmed(self) -> bool:
        if self.stage_c_inliers is None or self.stage_c_inlier_ratio is None:
            return False
        return self.stage_c_inliers >= 30 and self.stage_c_inlier_ratio >= 0.30

    def flagged(self) -> bool:
        """Whether this frame is flagged under the H-2 rule.

        Confirm-level signals flag unconditionally. Review-band pairs flag only if
        stage C confirms them. A review-band pair that stage C does *not* confirm
        is NOT flagged by that signal (it may still be flagged by the other signal).
        """
        if self.phash_role() == "confirm" or self.cosine_role() == "confirm":
            return True
        in_review = self.phash_role() == "review" or self.cosine_role() == "review"
        if in_review and self.stage_c_confirmed():
            return True
        return False


def make_hash_with_distance(reference: int, distance: int, *, seed_bits: tuple[int, ...] | None = None) -> int:
    """Construct a hash at an exact Hamming distance from ``reference``.

    Used by tests. Flips the first ``distance`` bit positions (0..distance-1) unless
    ``seed_bits`` names the positions to flip.
    """
    validate_hash(reference)
    if distance < 0 or distance > PHASH_BITS:
        raise ValueError("distance out of range")
    positions = list(range(distance)) if seed_bits is None else list(seed_bits)
    if len(positions) != distance or len(set(positions)) != distance:
        raise ValueError("seed_bits must name exactly `distance` distinct positions")
    if any(p < 0 or p >= PHASH_BITS for p in positions):
        raise ValueError("bit position out of range")
    result = reference
    for p in positions:
        result ^= 1 << p
    return result
