"""Detects circular hesitation/backtracking loops in CoT streams and prunes at safe checkpoints."""
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple


HESITATION_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bwait\b", re.I),
    re.compile(r"\bactually\b", re.I),
    re.compile(r"\bhold on\b", re.I),
    re.compile(r"\blet me (?:double[- ]check|re-?evaluate|recheck|verify again|think again)\b", re.I),
    re.compile(r"\bon second thought\b", re.I),
    re.compile(r"\bhmm+\b", re.I),
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
WORD_RE = re.compile(r"[A-Za-z0-9_]+")


class TracePrunerError(ValueError):
    """Raised when reasoning trace input or pruner configuration is invalid."""


@dataclass(frozen=True)
class PrunerConfig:
    """Thresholds controlling loop detection sensitivity and early-exit pruning."""

    shingle_size: int = 3
    similarity_threshold: float = 0.58
    min_repeat_windows: int = 2
    lookback_window: int = 6
    hesitation_boost: float = 0.12


@dataclass(frozen=True)
class LoopEvent:
    """Diagnostic record of a detected repetition or hesitation cycle."""

    segment_index: int
    matched_earlier_index: int
    jaccard_similarity: float
    hesitation_hits: int
    new_token_ratio: float
    segment_preview: str


@dataclass(frozen=True)
class PruneReport:
    """Result of scanning and pruning a Chain-of-Thought reasoning trace."""

    loop_detected: bool
    total_segments: int
    checkpoint_segment_index: int
    original_token_count: int
    pruned_token_count: int
    tokens_saved: int
    savings_ratio: float
    pruned_trace: str
    loop_events: Tuple[LoopEvent, ...]


def split_reasoning_segments(trace: str) -> List[str]:
    """Split a CoT trace into non-empty reasoning segments."""
    if not isinstance(trace, str) or not trace.strip():
        raise TracePrunerError("trace must be a non-empty string.")
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(trace.strip()) if p.strip()]
    return parts


def _word_tokens(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def _shingles(tokens: Sequence[str], k: int) -> Set[Tuple[str, ...]]:
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def shingle_jaccard(text_a: str, text_b: str, shingle_size: int = 3) -> float:
    """Compute Jaccard similarity over lowercased word k-shingles."""
    if shingle_size <= 0:
        raise TracePrunerError("shingle_size must be positive.")
    sa = _shingles(_word_tokens(text_a), shingle_size)
    sb = _shingles(_word_tokens(text_b), shingle_size)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _hesitation_count(segment: str) -> int:
    return sum(len(pat.findall(segment)) for pat in HESITATION_PATTERNS)


def _validate_config(cfg: PrunerConfig) -> None:
    if cfg.shingle_size <= 0:
        raise TracePrunerError("shingle_size must be positive.")
    if not (0.0 < cfg.similarity_threshold <= 1.0):
        raise TracePrunerError("similarity_threshold must be in (0, 1].")
    if cfg.min_repeat_windows <= 0:
        raise TracePrunerError("min_repeat_windows must be positive.")
    if cfg.lookback_window <= 0:
        raise TracePrunerError("lookback_window must be positive.")


def prune_reasoning_trace(trace: str, config: Optional[PrunerConfig] = None) -> PruneReport:
    """Detect circular reasoning loops and truncate trace at an early-exit checkpoint."""
    cfg = config or PrunerConfig()
    _validate_config(cfg)

    segments = split_reasoning_segments(trace)
    seg_tokens = [_word_tokens(seg) for seg in segments]
    total_tokens = sum(len(t) for t in seg_tokens)

    seen_vocab: Set[str] = set()
    loop_events: List[LoopEvent] = []
    consecutive_stalls = 0
    checkpoint_idx = len(segments)

    for idx, seg in enumerate(segments):
        toks = seg_tokens[idx]
        tok_set = set(toks)
        new_tok_ratio = (len(tok_set - seen_vocab) / len(tok_set)) if tok_set else 0.0
        seen_vocab.update(tok_set)

        hes_hits = _hesitation_count(seg)
        best_sim = 0.0
        best_match_idx = -1
        start = max(0, idx - cfg.lookback_window)
        for prev_idx in range(start, idx):
            sim = shingle_jaccard(seg, segments[prev_idx], shingle_size=cfg.shingle_size)
            if sim > best_sim:
                best_sim = sim
                best_match_idx = prev_idx

        effective_sim = min(1.0, best_sim + (cfg.hesitation_boost if hes_hits > 0 else 0.0))
        is_stalled_repeat = (
            best_match_idx >= 0
            and effective_sim >= cfg.similarity_threshold
            and new_tok_ratio <= 0.35
        )
        if is_stalled_repeat:
            consecutive_stalls += 1
            loop_events.append(
                LoopEvent(
                    segment_index=idx,
                    matched_earlier_index=best_match_idx,
                    jaccard_similarity=round(best_sim, 4),
                    hesitation_hits=hes_hits,
                    new_token_ratio=round(new_tok_ratio, 4),
                    segment_preview=seg[:60],
                )
            )
            if consecutive_stalls >= cfg.min_repeat_windows and checkpoint_idx == len(segments):
                checkpoint_idx = max(1, idx - cfg.min_repeat_windows + 1)
                break
        else:
            consecutive_stalls = 0

    kept_segments = segments[:checkpoint_idx]
    pruned_tokens = sum(len(seg_tokens[i]) for i in range(checkpoint_idx))
    saved = max(0, total_tokens - pruned_tokens)
    savings_ratio = round(saved / total_tokens, 4) if total_tokens > 0 else 0.0
    pruned_text = " ".join(kept_segments)

    return PruneReport(
        loop_detected=checkpoint_idx < len(segments),
        total_segments=len(segments),
        checkpoint_segment_index=checkpoint_idx,
        original_token_count=total_tokens,
        pruned_token_count=pruned_tokens,
        tokens_saved=saved,
        savings_ratio=savings_ratio,
        pruned_trace=pruned_text,
        loop_events=tuple(loop_events),
    )
