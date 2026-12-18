"""Speaker-labelled transcription, entirely on this machine (ADR-0001).

The ``privacy`` import below is load-bearing: it wires the local-only
contract (pyannote telemetry off, offline-ready) at import time, before any
module — including pyannote — can be imported. Do not remove or defer it.
"""

from transcriber import privacy  # noqa: F401  (load-bearing: ADR-0001)

__all__ = ["privacy"]