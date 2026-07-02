"""
embeddings.py — Semantic similarity scoring using sentence-transformers.

How it works:
1. Build a text representation for each candidate from their profile summary,
   career descriptions, and skill names.
2. Encode all candidates in batches (CPU-friendly, ~all-MiniLM-L6-v2).
3. Compute cosine similarity between the JD embedding and each candidate.
4. Cache results to disk so re-runs are instant.

This module is optional — if sentence-transformers is not installed,
score_semantic() returns 0.5 (neutral) for every candidate.
"""

from __future__ import annotations

import os
import sys
import hashlib
from typing import Any

import numpy as np

from config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CACHE_FILE,
    EMBEDDING_MODEL,
    CANDIDATE_IDS_CACHE,
    JD_TEXT,
)


def _build_candidate_text(candidate: dict[str, Any]) -> str:
    """
    Concatenate the most informative text fields into one string.
    
    CRITICAL: all-MiniLM-L6-v2 has a 256-512 token limit. Anything beyond that
    token window is completely ignored during encoding. We place critical 
    matching criteria (skills) at the FRONT to ensure they land inside the 
    first ~300 tokens.
    
    Structure: Skills FIRST → Headline → Current Role → Summary
    """
    parts = []

    # ── 1. SKILLS FIRST (most critical for matching) ─────────────────────
    skill_names = [s.get("name", "") for s in (candidate.get("skills") or [])]
    if skill_names:
        parts.append(f"Skills: {' '.join(skill_names[:30])}")  # cap at 30 skills

    # ── 2. HEADLINE (job title context) ──────────────────────────────────
    profile = candidate.get("profile", {})
    headline = profile.get("headline", "")
    if headline:
        parts.append(f"Title: {headline}")

    # ── 3. CURRENT ROLE (most recent work description) ───────────────────
    career = candidate.get("career_history") or []
    if career:
        current_role = career[0]
        current_title = current_role.get("title", "")
        current_desc = (current_role.get("description") or "")[:300]  # aggressive cap
        if current_title or current_desc:
            parts.append(f"Current: {current_title}. {current_desc}")

    # ── 4. SUMMARY (additional context, heavily truncated) ───────────────
    summary = profile.get("summary", "")[:200]  # reduced from 400
    if summary:
        parts.append(summary)

    # Total text should stay under ~400 tokens to guarantee critical content fits
    return " ".join(p for p in parts if p).strip()


def _load_model():
    """Load the sentence-transformer model, preferring local cache to avoid auth issues."""
    from sentence_transformers import SentenceTransformer
    import os

    # Try local_files_only first (avoids expired HF tokens / network calls)
    try:
        model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        print(f"[embeddings] Loaded model from local cache.")
        return model
    except Exception:
        pass

    # Fall back to normal (will attempt download if not cached)
    try:
        model = SentenceTransformer(EMBEDDING_MODEL)
        return model
    except Exception as e:
        raise RuntimeError(
            f"Cannot load model '{EMBEDDING_MODEL}'. "
            "Ensure it is cached locally or network is available. "
            f"Original error: {e}"
        )


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def build_embedding_scores(
    candidates: list[dict[str, Any]],
    force_recompute: bool = False,
) -> dict[str, float]:
    """
    Returns dict mapping candidate_id -> semantic similarity score [0, 1].

    Uses disk cache to avoid recomputing on repeated runs.
    Set force_recompute=True to ignore the cache.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[embeddings] sentence-transformers not installed — using neutral 0.5 scores")
        return {c["candidate_id"]: 0.5 for c in candidates}

    ids = [c["candidate_id"] for c in candidates]

    # ── Cache check ──────────────────────────────────────────────────────────
    if (
        not force_recompute
        and os.path.exists(EMBEDDING_CACHE_FILE)
        and os.path.exists(CANDIDATE_IDS_CACHE)
    ):
        cached_ids = np.load(CANDIDATE_IDS_CACHE, allow_pickle=True).tolist()
        cached_embs = np.load(EMBEDDING_CACHE_FILE)
        if cached_ids == ids:
            print(f"[embeddings] Loaded {len(ids)} embeddings from cache.")
            model = _load_model()
            jd_emb = model.encode([JD_TEXT], convert_to_numpy=True, show_progress_bar=False)[0]
            scores = {}
            for cid, emb in zip(cached_ids, cached_embs):
                sim = _cosine_sim(jd_emb, emb)
                scores[cid] = round((sim + 1.0) / 2.0, 4)   # scale [-1,1] -> [0,1]
            return scores

    # ── Encode ───────────────────────────────────────────────────────────────
    print(f"[embeddings] Loading model '{EMBEDDING_MODEL}' ...")
    model = _load_model()

    texts = [_build_candidate_text(c) for c in candidates]
    print(f"[embeddings] Encoding {len(texts)} candidates in batches of {EMBEDDING_BATCH_SIZE} ...")

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalize for faster cosine via dot product
    )

    jd_emb = model.encode(
        [JD_TEXT],
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )[0]

    # ── Cache to disk ─────────────────────────────────────────────────────────
    np.save(EMBEDDING_CACHE_FILE, embeddings)
    np.save(CANDIDATE_IDS_CACHE, np.array(ids, dtype=object))
    print(f"[embeddings] Saved embeddings to cache.")

    # ── Compute scores ────────────────────────────────────────────────────────
    # With normalized embeddings, cosine sim = dot product
    similarities = embeddings @ jd_emb   # shape (N,)
    scores = {}
    for cid, sim in zip(ids, similarities):
        # Cosine similarity range [-1, 1] -> scale to [0, 1]
        scores[cid] = round(float((sim + 1.0) / 2.0), 4)

    return scores
