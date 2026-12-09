"""Local-first hybrid memory indexing: Porter FTS5, lightweight vectors, and entity links."""

from __future__ import annotations

import array
import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback when NumPy is absent
    _np = None

VECTOR_DIM = 256
VECTOR_MODEL_HASH = "kadan-local-subword-v1"

STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "allright",
        "alright",
        "also",
        "although",
        "always",
        "am",
        "an",
        "and",
        "another",
        "any",
        "anything",
        "are",
        "aren",
        "arent",
        "around",
        "as",
        "at",
        "awesome",
        "back",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "bye",
        "can",
        "cannot",
        "cant",
        "come",
        "cool",
        "could",
        "couldn",
        "couldnt",
        "day",
        "days",
        "did",
        "didn",
        "didnt",
        "do",
        "does",
        "doesn",
        "doesnt",
        "doing",
        "don",
        "done",
        "dont",
        "down",
        "during",
        "each",
        "early",
        "else",
        "even",
        "ever",
        "every",
        "feel",
        "feeling",
        "feels",
        "few",
        "fine",
        "for",
        "from",
        "further",
        "get",
        "give",
        "glad",
        "go",
        "going",
        "good",
        "goodbye",
        "got",
        "great",
        "had",
        "hadn",
        "hadnt",
        "haha",
        "hahaha",
        "has",
        "hasn",
        "hasnt",
        "have",
        "haven",
        "havent",
        "having",
        "he",
        "hehe",
        "hello",
        "help",
        "her",
        "here",
        "heres",
        "hers",
        "herself",
        "hey",
        "hi",
        "him",
        "himself",
        "his",
        "hmm",
        "hope",
        "how",
        "id",
        "if",
        "ill",
        "im",
        "in",
        "into",
        "is",
        "isn",
        "isnt",
        "it",
        "its",
        "itself",
        "ive",
        "just",
        "keep",
        "know",
        "last",
        "late",
        "let",
        "like",
        "little",
        "lmao",
        "lol",
        "long",
        "look",
        "make",
        "many",
        "may",
        "maybe",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "myself",
        "nah",
        "need",
        "never",
        "new",
        "next",
        "nice",
        "no",
        "nope",
        "nor",
        "not",
        "nothing",
        "now",
        "of",
        "off",
        "oh",
        "ok",
        "okay",
        "on",
        "once",
        "one",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "please",
        "pretty",
        "really",
        "right",
        "said",
        "same",
        "say",
        "see",
        "she",
        "should",
        "shouldn",
        "shouldnt",
        "so",
        "some",
        "something",
        "sorry",
        "sound",
        "sounds",
        "still",
        "such",
        "sup",
        "sure",
        "take",
        "tell",
        "than",
        "thank",
        "thanks",
        "that",
        "thats",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "theres",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "though",
        "through",
        "time",
        "to",
        "today",
        "tomorrow",
        "tonight",
        "too",
        "try",
        "two",
        "uh",
        "um",
        "under",
        "until",
        "up",
        "us",
        "use",
        "used",
        "using",
        "very",
        "want",
        "was",
        "wasn",
        "wasnt",
        "way",
        "we",
        "welcome",
        "well",
        "were",
        "weren",
        "werent",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whos",
        "why",
        "will",
        "with",
        "without",
        "won",
        "wont",
        "work",
        "would",
        "wouldn",
        "wouldnt",
        "yeah",
        "yep",
        "yes",
        "yesterday",
        "yet",
        "yo",
        "you",
        "youd",
        "youll",
        "your",
        "youre",
        "yours",
        "yourself",
        "youve",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*", flags=re.UNICODE)
_SUFFIXES = (
    "ations",
    "ation",
    "ments",
    "ment",
    "ities",
    "ity",
    "iness",
    "ness",
    "ings",
    "ing",
    "iers",
    "ier",
    "ies",
    "ied",
    "ers",
    "est",
    "ed",
    "es",
    "ly",
    "s",
)


def normalize_entity(value: str) -> str:
    """Normalize an entity name for case/punctuation-insensitive graph matching."""
    cleaned = re.sub(r"[^\w\s-]+", " ", value.casefold(), flags=re.UNICODE)
    return " ".join(cleaned.split())[:120]


def light_stem(token: str) -> str:
    """Fast deterministic suffix normalizer aligned with Porter-style word forms."""
    t = token.casefold().strip("'_-")
    if len(t) <= 3:
        return t
    for suffix in _SUFFIXES:
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            stem = t[: -len(suffix)]
            if suffix in {"ies", "ied", "ier", "iers"}:
                return stem + "y"
            return stem
    return t


_CONTRACTION_SUFFIX_RE = re.compile(
    r"(?:n't|'(?:re|ve|ll|d|m|s))$", flags=re.IGNORECASE
)


def extract_query_terms(text: str, *, max_terms: int = 16) -> list[str]:
    """Extract distinctive terms (>=2 chars) without discarding short nouns/acronyms."""
    if not text or not text.strip():
        return []
    seen: set[str] = set()
    terms: list[str] = []
    # Keep short acronyms / proper nouns (e.g. "AI", "US", "Dad", "AWS", "WoW") and all non-stop words.
    for raw in _TOKEN_RE.findall(text):
        cleaned = raw.strip("'_-")
        if not cleaned or cleaned.isdigit():
            continue
        # Strip English contraction/possessive tails (e.g. "how'd" -> "how", "I'm" -> "I",
        # "Dad's" -> "Dad") before stopword and length checks so apostrophe fragments like
        # "'d" or "'m" never leak into FTS5 queries.
        if "'" in cleaned:
            stripped = _CONTRACTION_SUFFIX_RE.sub("", cleaned)
            if stripped:
                cleaned = stripped
        if not cleaned or cleaned.isdigit():
            continue
        lower = cleaned.casefold()
        if lower in STOP_WORDS:
            continue
        if len(lower) < 2:
            continue
        # Allow 2-char capitalized/title-case names & acronyms (e.g. Ai, Go, UK, AI, UI, S3)
        # while skipping lowercase 2-char fragments.
        if len(lower) == 2 and not (
            cleaned[0].isupper() or any(ch.isdigit() for ch in cleaned)
        ):
            continue
        if lower not in seen:
            seen.add(lower)
            terms.append(lower)
            if len(terms) >= max_terms:
                break
    return terms


def build_fts_or_expression(terms: Sequence[str]) -> str:
    """Build a safe SQLite FTS5 OR expression from sanitized tokens."""
    parts: list[str] = []
    seen: set[str] = set()
    for term in terms[:24]:
        for sub in re.findall(r"\w+", term, flags=re.UNICODE):
            norm = sub.casefold()
            # Never emit 1-character fragments (e.g. "d" from "how'd") or stopwords.
            if len(norm) < 2 or norm in STOP_WORDS or norm in seen:
                continue
            seen.add(norm)
            if len(norm) >= 3:
                parts.append(f'"{norm}"*')
            else:
                parts.append(f'"{norm}"')
    return " OR ".join(parts)


def _hash_feature(feature: str, dim: int = VECTOR_DIM) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


def _accumulate_text(
    buckets: list[float],
    text: str,
    *,
    weight: float,
    include_ngrams: bool = True,
    dim: int = VECTOR_DIM,
) -> None:
    if not text or weight <= 0:
        return
    terms = extract_query_terms(text, max_terms=120)
    if not terms:
        return
    prev_stem: str | None = None
    for term in terms:
        stem = light_stem(term)
        idx, sign = _hash_feature(f"w:{stem}", dim)
        buckets[idx] += sign * weight
        if stem != term:
            idx2, sign2 = _hash_feature(f"r:{term}", dim)
            buckets[idx2] += sign2 * (weight * 0.45)
        if prev_stem is not None:
            b_idx, b_sign = _hash_feature(f"bi:{prev_stem}_{stem}", dim)
            buckets[b_idx] += b_sign * (weight * 0.7)
        prev_stem = stem
        if include_ngrams and len(term) >= 4:
            padded = f"<{term}>"
            ngram_weight = weight * 0.25
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    g_idx, g_sign = _hash_feature(f"g{n}:{padded[i : i + n]}", dim)
                    buckets[g_idx] += g_sign * ngram_weight


def compute_memory_vector(
    *,
    title: str = "",
    markdown: str = "",
    entities: Sequence[str] = (),
    cues: Sequence[str] = (),
    tags: Sequence[str] = (),
    dim: int = VECTOR_DIM,
) -> list[float]:
    """Compute an L2-normalized local semantic/subword vector for a memory."""
    buckets = [0.0] * dim
    _accumulate_text(buckets, title, weight=2.5, dim=dim)
    for entity in entities:
        _accumulate_text(buckets, entity, weight=3.0, dim=dim)
    for cue in cues:
        _accumulate_text(buckets, cue, weight=2.1, dim=dim)
    for tag in tags:
        _accumulate_text(buckets, tag, weight=1.8, dim=dim)
    _accumulate_text(buckets, markdown, weight=1.0, dim=dim)
    norm = math.sqrt(sum(v * v for v in buckets))
    if norm <= 1e-12:
        return buckets
    inv = 1.0 / norm
    return [v * inv for v in buckets]


def compute_query_vector(
    query: str,
    recent_context: str = "",
    *,
    dim: int = VECTOR_DIM,
) -> list[float]:
    """Compute an L2-normalized query vector blending the active message and recent context."""
    buckets = [0.0] * dim
    _accumulate_text(buckets, query, weight=2.2, dim=dim)
    if recent_context:
        _accumulate_text(buckets, recent_context, weight=0.45, dim=dim)
    norm = math.sqrt(sum(v * v for v in buckets))
    if norm <= 1e-12:
        return buckets
    inv = 1.0 / norm
    return [v * inv for v in buckets]


def pack_vector(vec: Sequence[float]) -> bytes:
    """Serialize float32 vector into compact little-endian SQLite BLOB."""
    buf = array.array("f", vec)
    return buf.tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    buf = array.array("f")
    buf.frombytes(blob)
    return list(buf)


def score_vectors(
    query_vec: Sequence[float],
    candidates: Sequence[tuple[str, bytes]],
    *,
    min_score: float = 0.12,
) -> list[tuple[str, float]]:
    """Compute exact cosine similarity against L2-normalized candidate BLOBs."""
    if not candidates or not query_vec:
        return []
    q_norm = math.sqrt(sum(v * v for v in query_vec))
    if q_norm <= 1e-12:
        return []
    dim = len(query_vec)
    expected_bytes = dim * 4
    valid = [(cid, blob) for cid, blob in candidates if len(blob) == expected_bytes]
    if not valid:
        return []

    scored: list[tuple[str, float]] = []
    if _np is not None:
        q = _np.asarray(query_vec, dtype=_np.float32)
        raw = b"".join(blob for _, blob in valid)
        mat = _np.frombuffer(raw, dtype=_np.float32).reshape(len(valid), dim)
        dots = mat @ q
        for idx, val in enumerate(dots.tolist()):
            if val >= min_score:
                scored.append((valid[idx][0], float(val)))
    else:
        for cid, blob in valid:
            vec = array.array("f")
            vec.frombytes(blob)
            dot = sum(a * b for a, b in zip(query_vec, vec, strict=False))
            if dot >= min_score:
                scored.append((cid, float(dot)))

    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def find_similar_vector_pairs(
    vectors: Sequence[tuple[str, bytes]],
    *,
    min_similarity: float = 0.78,
    limit: int = 20,
    dim: int = VECTOR_DIM,
) -> list[tuple[str, str, float]]:
    """Find top near-duplicate memory pairs for idle consolidation."""
    expected_bytes = dim * 4
    valid = [(cid, blob) for cid, blob in vectors if len(blob) == expected_bytes]
    if len(valid) < 2:
        return []
    pairs: list[tuple[str, str, float]] = []
    if _np is not None:
        raw = b"".join(blob for _, blob in valid)
        mat = _np.frombuffer(raw, dtype=_np.float32).reshape(len(valid), dim)
        sim = mat @ mat.T
        n = len(valid)
        for i in range(n):
            row = sim[i]
            for j in range(i + 1, n):
                val = float(row[j])
                if val >= min_similarity:
                    pairs.append((valid[i][0], valid[j][0], val))
    else:
        unpacked = [(cid, unpack_vector(blob)) for cid, blob in valid]
        n = len(unpacked)
        for i in range(n):
            cid_i, vec_i = unpacked[i]
            for j in range(i + 1, n):
                cid_j, vec_j = unpacked[j]
                val = sum(a * b for a, b in zip(vec_i, vec_j, strict=False))
                if val >= min_similarity:
                    pairs.append((cid_i, cid_j, float(val)))
    pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
    return pairs[:limit]


def fuse_hybrid_rankings(
    *,
    lexical_ids: Sequence[str],
    semantic_scores: Sequence[tuple[str, float]],
    entity_ids: Sequence[str],
    graph_neighbor_ids: Sequence[str],
    metadata_by_id: dict[str, dict[str, object]],
    now: datetime | None = None,
    lexical_bm25: Mapping[str, float] | None = None,
    context_lexical_ids: Sequence[str] = (),
    context_entity_ids: Sequence[str] = (),
    corpus_size: int = 0,
) -> list[tuple[str, float, list[str]]]:
    """Fuse lexical BM25, semantic vector, and entity-graph rankings with RRF + quality gating."""
    current = now or datetime.now(UTC)
    scores: dict[str, float] = {}
    reasons: dict[str, set[str]] = {}

    def add(mid: str, delta: float, reason: str) -> None:
        if mid not in metadata_by_id:
            return
        scores[mid] = scores.get(mid, 0.0) + delta
        reasons.setdefault(mid, set()).add(reason)

    semantic_cos_by_id = dict(semantic_scores)
    entity_set = set(entity_ids)
    large_corpus = corpus_size >= 50

    for rank, mid in enumerate(lexical_ids, start=1):
        delta = 1.15 / (25.0 + rank)
        # On large memory stores, a lone stray lexical term with weak BM25 and no
        # semantic/entity confirmation should not get a full rank-1 RRF score.
        if (
            large_corpus
            and lexical_bm25 is not None
            and mid not in entity_set
            and semantic_cos_by_id.get(mid, 0.0) < 0.24
        ):
            bm25_mag = abs(float(lexical_bm25.get(mid, 0.0)))
            if bm25_mag < 16.0:
                delta *= 0.5
        add(mid, delta, "lexical")

    for rank, (mid, cos) in enumerate(semantic_scores, start=1):
        add(mid, (1.0 + max(0.0, min(1.0, cos)) * 0.5) / (25.0 + rank), "semantic")

    for rank, mid in enumerate(entity_ids, start=1):
        add(mid, 1.25 / (20.0 + rank), "entity")

    for rank, mid in enumerate(graph_neighbor_ids, start=1):
        add(mid, 0.55 / (30.0 + rank), "graph")

    # Recent-context matches may reinforce candidates already supported by the
    # active message, but never conjure standalone hits when the message itself
    # has no matching lexical, entity, or strong semantic signal.
    primary_supported = {
        mid
        for mid, sigs in reasons.items()
        if (
            "lexical" in sigs
            or "entity" in sigs
            or ("semantic" in sigs and semantic_cos_by_id.get(mid, 0.0) >= 0.30)
        )
    }
    for rank, mid in enumerate(context_lexical_ids, start=1):
        if mid in primary_supported:
            add(mid, 0.45 / (25.0 + rank), "lexical")
    for rank, mid in enumerate(context_entity_ids, start=1):
        if mid in primary_supported:
            add(mid, 0.55 / (20.0 + rank), "entity")

    semantic_only_min_cos = 0.36 if large_corpus else 0.26
    results: list[tuple[str, float, list[str]]] = []
    for mid, base_score in scores.items():
        # Filter out weak semantic-only subword noise that has no lexical, entity, or graph support.
        if (
            reasons[mid] == {"semantic"}
            and semantic_cos_by_id.get(mid, 0.0) < semantic_only_min_cos
        ):
            continue
        meta = metadata_by_id[mid]
        confidence = float(meta.get("confidence", 0.8))
        recall_count = int(meta.get("recall_count", 0))
        pinned = bool(meta.get("pinned", False))
        updated_at = meta.get("updated_at")
        if isinstance(updated_at, datetime):
            age_days = max(0.0, (current - updated_at).total_seconds() / 86400.0)
        else:
            age_days = 0.0
        conf_mult = 0.75 + 0.25 * max(0.0, min(1.0, confidence))
        recency_mult = 0.85 + 0.15 * math.exp(-age_days / 180.0)
        reinforce_mult = 1.0 + min(0.18, 0.03 * math.log1p(max(0, recall_count)))
        pinned_mult = 1.08 if pinned else 1.0
        # Slight bonus when multiple independent signals agree (e.g., lexical + semantic + entity).
        signal_count = len(reasons[mid])
        consensus_mult = 1.0 + 0.08 * max(0, signal_count - 1)
        final = (
            base_score
            * conf_mult
            * recency_mult
            * reinforce_mult
            * pinned_mult
            * consensus_mult
        )
        results.append((mid, final, sorted(reasons[mid])))

    results.sort(key=lambda item: (-item[1], item[0]))
    return results


def extract_entity_candidates(text: str, known_entities: Iterable[str]) -> list[str]:
    """Match normalized known entities present in text (whole-word/phrase boundary)."""
    if not text or not text.strip():
        return []
    hay = f" {normalize_entity(text)} "
    matched: list[str] = []
    seen: set[str] = set()
    for ent in known_entities:
        norm = normalize_entity(ent)
        if not norm or norm in seen or len(norm) < 2:
            continue
        if f" {norm} " in hay:
            seen.add(norm)
            matched.append(norm)
    return matched
