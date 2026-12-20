# Re-export the public API so `from signwriting_evaluation.metrics.similarity_v3 import X` works.
from signwriting_evaluation.metrics.similarity_v3.similarity_v3 import (  # noqa: F401
    DEFAULT_MIRROR_PENALTY,
    DEFAULT_TIME_TOLERANCE_S,
    SignWritingSimilarityV3Metric,
    TimedSegment,
    mirror_fsw,
    text_to_signs,
)
