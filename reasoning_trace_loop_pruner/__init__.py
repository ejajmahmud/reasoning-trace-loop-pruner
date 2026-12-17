"""Reasoning Trace Loop Pruner: CoT circular hesitation detector and checkpoint pruner."""
from .core import (
    LoopEvent,
    PruneReport,
    PrunerConfig,
    TracePrunerError,
    prune_reasoning_trace,
    shingle_jaccard,
    split_reasoning_segments,
)

__version__ = "0.1.0"
__all__ = [
    "LoopEvent",
    "PruneReport",
    "PrunerConfig",
    "TracePrunerError",
    "prune_reasoning_trace",
    "shingle_jaccard",
    "split_reasoning_segments",
]
