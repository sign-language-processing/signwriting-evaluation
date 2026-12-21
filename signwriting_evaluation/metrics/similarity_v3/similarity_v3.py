from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Optional

import numpy as np
from signwriting.formats.swu_to_fsw import swu2fsw
from signwriting.tokenizer import normalize_signwriting
from signwriting.utils.mirror import mirror_sign

from signwriting_evaluation import _similarity_rs
from signwriting_evaluation.metrics.base import SignWritingMetric, validate_corpus_score_input

DEFAULT_MIRROR_PENALTY: float = 0.92
DEFAULT_TIME_TOLERANCE_S: float = 2.5
TimedSegment = tuple[str, float, float]


@cache
def text_to_signs(text: Optional[str]) -> tuple[str, ...]:
    """Normalize an FSW or SWU string into a tuple of individual FSW sign tokens."""
    if not text:
        return ()
    fsw = swu2fsw(text) if any(ord(ch) > 127 for ch in text) else text
    return tuple(normalize_signwriting(fsw).split())


@cache
def mirror_fsw(fsw: str) -> Optional[str]:
    """Horizontally mirror a single FSW sign string (cached; returns None on malformed input)."""
    try:
        return mirror_sign(fsw)
    except Exception:
        return None


def _mirror_clip(signs: Sequence[str]) -> list[str]:
    return [mirror_fsw(s) or s for s in signs]


def _expand_timed_segments(segments: Optional[Sequence[TimedSegment]]) -> tuple[list[str], list[tuple[float, float]]]:
    """Expand ``(text, start_s, end_s)`` segments into per-sign FSW tokens and ``(start, end)`` intervals."""
    if not segments:
        return [], []
    signs: list[str] = []
    times: list[tuple[float, float]] = []
    for text, start_s, end_s in segments:
        toks = text_to_signs(text)
        if not toks:
            continue
        t0 = float(start_s)
        t1 = float(end_s)
        if t1 < t0:
            t0, t1 = t1, t0
        k = len(toks)
        if k == 1:
            signs.append(toks[0])
            times.append((t0, t1))
        else:
            dt = (t1 - t0) / k
            for idx, tok in enumerate(toks):
                signs.append(tok)
                times.append((t0 + idx * dt, t0 + (idx + 1) * dt))
    return signs, times


class SignWritingSimilarityV3Metric(SignWritingMetric):
    """Multi-resolution phonological Weighted Soft-F1 SignWriting similarity metric (v3).

    Backed by the native Rust ``_similarity_rs.ScorerV3`` kernel with per-class analytical + Hungarian
    matching, smooth multiplicative identity/position similarity, 3D WiLoR handshape + rendered glyph
    visual + ISWA 2010 phonological base-shape distances, hierarchical facial-zone weights, chain-only
    reading-order regularization for fingerspelling, complexity-weighted monotonic Soft-Edit sequence
    alignment with synergy-gated local 1<->2 head-aligned merging, and temporally pruned timed scoring.
    """

    SYMMETRIC = True

    def __init__(self, implicit: bool = True, mirror_penalty: float = DEFAULT_MIRROR_PENALTY):
        super().__init__(name="SymbolsDistancesV3")
        self.implicit = bool(implicit)
        self.mirror_penalty = float(mirror_penalty)
        self._rs = _similarity_rs.ScorerV3(self.implicit, self.mirror_penalty)

    def score_single_sign(self, hypothesis: str, reference: str) -> float:
        """Score a single FSW sign pair without mirroring."""
        return float(self._rs.score_single(hypothesis, reference))

    def score(self, hypothesis: Optional[str], reference: Optional[str]) -> float:
        """Score a hypothesis FSW/SWU string against a reference string (single- or multi-sign)."""
        if hypothesis is None or reference is None:
            return 0.0
        hyp_signs = text_to_signs(hypothesis)
        ref_signs = text_to_signs(reference)
        if not hyp_signs or not ref_signs:
            return 0.0
        if len(hyp_signs) == 1 and len(ref_signs) == 1:
            direct = float(self._rs.score_single(hyp_signs[0], ref_signs[0]))
            if self.mirror_penalty <= 0.0:
                return direct
            mir = mirror_fsw(ref_signs[0])
            if not mir:
                return direct
            return float(max(direct, self.mirror_penalty * self._rs.score_single(hyp_signs[0], mir)))

        ref_mir = [_mirror_clip(ref_signs)] if self.mirror_penalty > 0.0 else []
        raw = self._rs.score_clips([list(hyp_signs)], [list(ref_signs)], ref_mir)
        return float(np.frombuffer(raw, dtype="<f4")[0])

    def score_all_numpy(
        self,
        hypotheses: list[Optional[str]],
        references: list[Optional[str]],
    ) -> np.ndarray:
        """Compute the full [len(hypotheses), len(references)] float32 similarity matrix in Rust."""
        n_h, n_r = len(hypotheses), len(references)
        if n_h == 0 or n_r == 0:
            return np.zeros((n_h, n_r), dtype=np.float32)
        hyp_clips = [list(text_to_signs(h)) for h in hypotheses]
        ref_tuples = [text_to_signs(r) for r in references]
        ref_clips = [list(t) for t in ref_tuples]
        ref_mir = [_mirror_clip(t) for t in ref_tuples] if self.mirror_penalty > 0.0 else []
        raw = self._rs.score_clips(hyp_clips, ref_clips, ref_mir)
        return np.frombuffer(raw, dtype="<f4").reshape(n_h, n_r).copy()

    def score_all(
        self,
        hypotheses: list[Optional[str]],
        references: list[Optional[str]],
        progress_bar: bool = False,
    ) -> list[list[float]]:
        """Compute all-pairs similarity as a nested list of Python floats (parallel Rust backend)."""
        if not hypotheses:
            return []
        if not references:
            return [[] for _ in hypotheses]
        return self.score_all_numpy(hypotheses, references).tolist()

    def score_timed(
        self,
        hypothesis: Optional[Sequence[TimedSegment]],
        reference: Optional[Sequence[TimedSegment]],
        tolerance_s: float = DEFAULT_TIME_TOLERANCE_S,
    ) -> float:
        """Score two timed SignWriting sequences of ``(fsw_or_swu, start_s, end_s)`` segments.

        Applies Gaussian temporal proximity weighting ``exp(-0.5 * (d / tolerance_s)^2)`` over mean
        boundary displacement ``d = 0.5 * (|s_a - s_b| + |e_a - e_b|) = max(|mid_a - mid_b|, 0.5 * |dur_a - dur_b|)``
        — gently penalizing any timing shift (even within overlap) as well as duration mismatch —
        and prunes comparisons beyond ``3.5 * tolerance_s`` before scoring so long sequences run in
        near-linear time without spurious distant alignments. Passing ``tolerance_s <= 0`` disables
        temporal gating (equivalent to untimed Soft-Edit).
        """
        h_signs, h_times = _expand_timed_segments(hypothesis)
        r_signs, r_times = _expand_timed_segments(reference)
        if not h_signs or not r_signs:
            return 0.0
        ref_mir = [_mirror_clip(r_signs)] if self.mirror_penalty > 0.0 else []
        raw = self._rs.score_timed_clips([h_signs], [h_times], [r_signs], [r_times], ref_mir, float(tolerance_s))
        return float(np.frombuffer(raw, dtype="<f4")[0])

    def score_timed_all_numpy(
        self,
        hypotheses: Sequence[Optional[Sequence[TimedSegment]]],
        references: Sequence[Optional[Sequence[TimedSegment]]],
        tolerance_s: float = DEFAULT_TIME_TOLERANCE_S,
    ) -> np.ndarray:
        """Compute the full [len(hypotheses), len(references)] float32 timed similarity matrix in Rust."""
        n_h, n_r = len(hypotheses), len(references)
        if n_h == 0 or n_r == 0:
            return np.zeros((n_h, n_r), dtype=np.float32)
        h_exp = [_expand_timed_segments(h) for h in hypotheses]
        r_exp = [_expand_timed_segments(r) for r in references]
        hyp_clips = [s for s, _ in h_exp]
        hyp_times = [t for _, t in h_exp]
        ref_clips = [s for s, _ in r_exp]
        ref_times = [t for _, t in r_exp]
        ref_mir = [_mirror_clip(s) for s in ref_clips] if self.mirror_penalty > 0.0 else []
        raw = self._rs.score_timed_clips(hyp_clips, hyp_times, ref_clips, ref_times, ref_mir, float(tolerance_s))
        return np.frombuffer(raw, dtype="<f4").reshape(n_h, n_r).copy()

    def score_timed_all(
        self,
        hypotheses: Sequence[Optional[Sequence[TimedSegment]]],
        references: Sequence[Optional[Sequence[TimedSegment]]],
        tolerance_s: float = DEFAULT_TIME_TOLERANCE_S,
    ) -> list[list[float]]:
        """Compute all-pairs timed similarity as a nested list of Python floats."""
        if not hypotheses:
            return []
        if not references:
            return [[] for _ in hypotheses]
        return self.score_timed_all_numpy(hypotheses, references, tolerance_s=tolerance_s).tolist()

    def score_self(self, hypotheses: Sequence[Optional[str]], progress_bar: bool = False) -> list[list[float]]:
        """Compute all-pairs self-similarity via the parallel Rust backend."""
        hyps = list(hypotheses)
        return self.score_all(hyps, hyps, progress_bar=progress_bar)

    def corpus_score(
        self,
        hypotheses: Sequence[Optional[str]],
        references: Sequence[Sequence[Optional[str]]],
    ) -> float:
        """Mean over hypotheses of max similarity across reference sets (``[num_ref_sets][num_hyps]``)."""
        validate_corpus_score_input(hypotheses, references)
        if not hypotheses or not references:
            return 0.0
        total = 0.0
        for hyp, refs in zip(hypotheses, zip(*references)):
            total += max(self.score(hyp, ref) for ref in refs)
        return float(total / len(hypotheses))
