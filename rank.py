"""
rank.py — Main entry point.

Usage:
    python rank.py
    python rank.py --candidates ../candidates.jsonl --out NovaAI.csv
    python rank.py --candidates ../candidates.jsonl.gz --out NovaAI.csv
    python rank.py --skip-embeddings   # pure rule-based, fastest

Pipeline:
    1. Load candidates from .jsonl or .jsonl.gz
    2. Honeypot detection — flag impossible profiles (score = 0)
    3. Rule-based scoring for all candidates (fast, CPU, < 30s)
    4. Pre-filter to top PREFILTER_N by rule score
    5. Semantic embedding scoring on pre-filtered set (~2-3 min on CPU)
    6. Weighted combination of all components
    7. Final sort, tie-break, top-100 selection
    8. Reasoning generation
    9. Write + validate CSV
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from typing import Any

# ── Make sure imports work whether run from solution/ or from parent dir ──────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CANDIDATES_FILE,
    CANDIDATES_GZ,
    OUTPUT_FILE,
    PREFILTER_N,
    TOP_N,
    WEIGHT_CAREER,
    WEIGHT_EDUCATION,
    WEIGHT_EXPERIENCE,
    WEIGHT_SEMANTIC,
    WEIGHT_SIGNALS,
    WEIGHT_SKILLS,
)
from honeypot import is_honeypot
from scorers import score_career, score_education, score_experience, score_signals, score_skills
from reasoning import generate_reasoning


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_candidates(path: str) -> list[dict[str, Any]]:
    """Load candidates from .jsonl or .jsonl.gz file."""
    print(f"[rank] Loading candidates from: {path}")
    t0 = time.time()

    candidates = []
    opener = gzip.open if path.endswith(".gz") else open
    mode = "rt" if path.endswith(".gz") else "r"

    with opener(path, mode, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))

    print(f"[rank] Loaded {len(candidates):,} candidates in {time.time()-t0:.1f}s")
    return candidates


def write_csv(rows: list[dict], out_path: str) -> None:
    """Write submission CSV. Rows must already be sorted by rank."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[rank] Written {len(rows)} rows -> {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    candidates_path: str,
    output_path: str,
    skip_embeddings: bool = False,
) -> None:
    wall_start = time.time()

    # ── 1. Load ───────────────────────────────────────────────────────────────
    candidates = load_candidates(candidates_path)

    # ── 2. Rule-based scoring (all candidates) ────────────────────────────────
    print("[rank] Running rule-based scoring ...")
    t0 = time.time()

    rule_results = []
    honeypot_count = 0

    for cand in candidates:
        cid = cand["candidate_id"]

        # Honeypot check first
        flagged, hp_reason = is_honeypot(cand)
        if flagged:
            honeypot_count += 1
            rule_results.append({
                "candidate": cand,
                "rule_score": 0.0,
                "is_honeypot": True,
                "hp_reason": hp_reason,
                "s_skills": 0.0,
                "s_career": 0.0,
                "s_exp": 0.0,
                "s_edu": 0.0,
                "s_signals": 0.0,
            })
            continue

        s_skills  = score_skills(cand)
        s_career  = score_career(cand)
        s_exp     = score_experience(cand)
        s_edu     = score_education(cand)
        s_signals = score_signals(cand)

        # Rule-only composite (no semantic yet)
        rule_score = (
            WEIGHT_SKILLS   * s_skills
            + WEIGHT_CAREER * s_career
            + WEIGHT_EXPERIENCE * s_exp
            + WEIGHT_EDUCATION * s_edu
            + WEIGHT_SIGNALS * s_signals
        ) / (1.0 - WEIGHT_SEMANTIC)   # re-normalise since semantic is 0 here

        rule_results.append({
            "candidate": cand,
            "rule_score": rule_score,
            "is_honeypot": False,
            "hp_reason": "",
            "s_skills": s_skills,
            "s_career": s_career,
            "s_exp": s_exp,
            "s_edu": s_edu,
            "s_signals": s_signals,
        })

    print(
        f"[rank] Rule scoring done in {time.time()-t0:.1f}s  |  "
        f"honeypots flagged: {honeypot_count}"
    )

    # ── 3. Pre-filter top N for embedding scoring ─────────────────────────────
    rule_results.sort(key=lambda x: x["rule_score"], reverse=True)
    
    # Dual-path pre-filtering: combine rule-based + BM25 semantic
    print(f"[rank] Building BM25 index for semantic safety net...")
    t0 = time.time()
    
    from rank_bm25 import BM25Okapi
    
    # Build corpus from career descriptions + summaries
    corpus_texts = []
    for r in rule_results:
        c = r["candidate"]
        parts = []
        parts.append(c.get("profile", {}).get("summary", "") or "")
        for role in c.get("career_history", []) or []:
            parts.append(role.get("description", "") or "")
        corpus_texts.append(" ".join(parts))
    
    # Tokenize (simple whitespace split, lowercased)
    tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # Query with JD text
    from config import JD_TEXT
    jd_query = JD_TEXT.lower().split()
    bm25_scores = bm25.get_scores(jd_query)
    
    # Rank by BM25
    bm25_ranked = sorted(
        [(r, score) for r, score in zip(rule_results, bm25_scores)],
        key=lambda x: x[1],
        reverse=True
    )
    
    print(f"[rank] BM25 indexing done in {time.time()-t0:.1f}s")
    
    # Merge: top 3K rule-based + top 2K BM25-based (deduplicate by candidate_id)
    seen_ids = set()
    top_pool_candidates = []
    
    # Add top 3K from rule ranking
    for r in rule_results[:3000]:
        if r["is_honeypot"]:
            continue
        cid = r["candidate"]["candidate_id"]
        if cid not in seen_ids:
            top_pool_candidates.append(r)
            seen_ids.add(cid)
    
    # Add top 2K from BM25 ranking
    for r, bm25_score in bm25_ranked[:2000]:
        if r["is_honeypot"]:
            continue
        cid = r["candidate"]["candidate_id"]
        if cid not in seen_ids:
            top_pool_candidates.append(r)
            seen_ids.add(cid)
    
    print(f"[rank] Merged prefilter pool size: {len(top_pool_candidates)} (deduplicated)")
    
    top_pool = top_pool_candidates
    top_candidates = [r["candidate"] for r in top_pool]

    # ── 4. Semantic embedding scoring ─────────────────────────────────────────
    semantic_scores: dict[str, float] = {}

    if not skip_embeddings and len(top_candidates) > 0:
        print(f"[rank] Running semantic scoring on top {len(top_candidates):,} candidates ...")
        from embeddings import build_embedding_scores
        semantic_scores = build_embedding_scores(top_candidates)
    else:
        print("[rank] Skipping embeddings (--skip-embeddings flag or empty pool)")
        semantic_scores = {c["candidate_id"]: 0.5 for c in top_candidates}

    # ── 5. Final composite score ──────────────────────────────────────────────
    print("[rank] Computing final composite scores ...")
    final_results = []

    for r in top_pool:
        cid = r["candidate"]["candidate_id"]
        sem = semantic_scores.get(cid, 0.5)

        final_score = (
            WEIGHT_SKILLS       * r["s_skills"]
            + WEIGHT_CAREER     * r["s_career"]
            + WEIGHT_EXPERIENCE * r["s_exp"]
            + WEIGHT_EDUCATION  * r["s_edu"]
            + WEIGHT_SIGNALS    * r["s_signals"]
            + WEIGHT_SEMANTIC   * sem
        )

        final_results.append({
            "candidate": r["candidate"],
            "score": final_score,
            "s_skills": r["s_skills"],
            "s_career": r["s_career"],
            "s_exp": r["s_exp"],
            "s_edu": r["s_edu"],
            "s_signals": r["s_signals"],
            "s_semantic": sem,
        })

    # ── 6. Sort: score desc, then candidate_id asc for tie-break ─────────────
    # Tie-break by candidate_id ascending (lexicographic) as required by spec
    final_results.sort(
        key=lambda x: (-round(x["score"], 4), x["candidate"]["candidate_id"])
    )

    # ── 7. Take top 100 ───────────────────────────────────────────────────────
    top100 = final_results[:TOP_N]

    # ── 8. Generate reasoning + build output rows ─────────────────────────────
    print("[rank] Generating reasoning ...")
    output_rows = []

    for rank_idx, r in enumerate(top100, start=1):
        cand = r["candidate"]
        cid = cand["candidate_id"]
        score = r["score"]

        component_scores = {
            "skills":    r["s_skills"],
            "career":    r["s_career"],
            "experience": r["s_exp"],
            "education": r["s_edu"],
            "signals":   r["s_signals"],
            "semantic":  r["s_semantic"],
        }

        reason = generate_reasoning(cand, rank_idx, component_scores)

        output_rows.append({
            "candidate_id": cid,
            "rank": rank_idx,
            "score": round(score, 4),
            "reasoning": reason,
        })

    # ── 9. Write CSV ──────────────────────────────────────────────────────────
    write_csv(output_rows, output_path)

    # ── 10. Quick stats ───────────────────────────────────────────────────────
    total_wall = time.time() - wall_start
    print(f"\n{'='*60}")
    print(f"[rank] Done in {total_wall:.1f}s")
    print(f"[rank] Top-1 : {output_rows[0]['candidate_id']}  score={output_rows[0]['score']:.4f}")
    print(f"[rank] Top-5 scores: {[r['score'] for r in output_rows[:5]]}")
    print(f"[rank] Honeypots excluded from top pool: {honeypot_count}")
    print(f"{'='*60}\n")

    # ── 11. Run built-in validator ────────────────────────────────────────────
    _quick_validate(output_path)


def _quick_validate(csv_path: str) -> None:
    """Run the challenge's own validate_submission.py if available."""
    validator = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "validate_submission.py")
    if os.path.exists(validator):
        import subprocess
        result = subprocess.run(
            [sys.executable, validator, csv_path],
            capture_output=True, text=True
        )
        print("[validator]", result.stdout.strip() or result.stderr.strip())
    else:
        print("[rank] validate_submission.py not found — skipping format check")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_candidates_path(cli_path: str | None) -> str:
    """Find the candidates file from CLI arg or default locations."""
    if cli_path:
        if os.path.exists(cli_path):
            return cli_path
        raise FileNotFoundError(f"Candidates file not found: {cli_path}")

    for p in [CANDIDATES_FILE, CANDIDATES_GZ]:
        if os.path.exists(p):
            return p

    raise FileNotFoundError(
        "Cannot find candidates.jsonl or candidates.jsonl.gz. "
        "Pass --candidates <path> explicitly."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Redrob Hackathon — Candidate Ranker (NovaAI)"
    )
    parser.add_argument(
        "--candidates",
        default=None,
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    parser.add_argument(
        "--out",
        default=OUTPUT_FILE,
        help="Output CSV path (default: NovaAI.csv in solution/)",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Run rule-based scoring only (faster, no sentence-transformers)",
    )
    args = parser.parse_args()

    candidates_path = _resolve_candidates_path(args.candidates)
    run_pipeline(
        candidates_path=candidates_path,
        output_path=args.out,
        skip_embeddings=args.skip_embeddings,
    )


if __name__ == "__main__":
    main()
