"""RHAN-ATLAS implementation package.

Wave 0 provides the package skeleton, frozen interface names, schema ids, and
version strings. Wave 0.2 adds the independent exact-enumeration oracle. Wave 1
adds schema-bound records, observation canonicalization, evidence records/neutral
semantics, audit, serialization, and typed config. Wave 2 adds production
discrete assignment (Murty and branch-and-bound). Wave 3 adds typed visual
measurements, `visual-ontology-v1`, calibration artifacts, and the factor compiler
in `rhan_atlas.perception`. Particle filtering, FL-RBPF, UKF, training, and active
perception remain out of scope; the package root does not import Torch.
"""

from rhan_atlas.contracts import (
    CONTRACT_VERSION,
    RHAN_ATLAS_VERSION,
    SCHEMA_VERSION,
    SCHEMA_IDS,
    SUBSYSTEMS,
)
from rhan_atlas.verification.oracle import ExactEnumerationOracle, oracle

# Wave 1 modules are intentionally not imported at package root.  In particular,
# keeping observation/NumPy out of this import preserves the oracle's independent
# standard-library-only path.

__version__ = RHAN_ATLAS_VERSION
__all__ = [
    "__version__",
    "CONTRACT_VERSION",
    "RHAN_ATLAS_VERSION",
    "SCHEMA_VERSION",
    "SCHEMA_IDS",
    "SUBSYSTEMS",
    "ExactEnumerationOracle",
    "oracle",
]
