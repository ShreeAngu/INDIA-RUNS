# NovaAI — Redrob Hackathon Submission

**Team:** NovaAI  
**Challenge:** Intelligent Candidate Discovery & Ranking Challenge  
**Version:** 3.1

---

## Architecture

A hybrid scoring pipeline combining rule-based feature engineering, BM25
semantic pre-filtering, and local sentence-transformer embeddings.

```
candidates.jsonl (100K)
        │
        ▼
┌─────────────────────────────────────┐
│  Honeypot Detection                 │  → Score 0.0, excluded from pool
│  (impossible profiles filtered out) │  Parallel-role aware (v3)
└─────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│  Rule-Based Scoring (all 100K)      │  ~27s on CPU
│  • Skills scorer       (30%)        │
│  • Career scorer       (28%)        │
│  • Experience scorer   (12%)        │  Elite signal boost for juniors (v3)
│  • Education scorer     (5%)        │
│  • Signals scorer       (7%)        │  Safety cap for inactive (v3)
└─────────────────────────────────────┘
        │
        ▼ Dual-path: top 3K rule + top 2K BM25 → ~3,682 merged
┌─────────────────────────────────────┐
│  Semantic Embedding Scoring (18%)   │  ~15s on CPU
│  Model: all-MiniLM-L6-v2 (~80MB)   │  Token-window protected (v3)
│  Skills placed FIRST in text        │  Always encoded within 512 tokens
│  Cached to disk on first run        │
└─────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│  Final Composite Score              │
│  Sort by score desc, CAND_id asc    │
└─────────────────────────────────────┘
        │
        ▼ top 100
┌─────────────────────────────────────┐
│  Reasoning Generation               │
│  Grounded in actual profile facts   │
└─────────────────────────────────────┘
        │
        ▼
   NovaAI.csv  ✅
```

---

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce submission

```bash
# From the solution/ directory:
python rank.py --candidates ../candidates.jsonl --out NovaAI.csv
```

Or with gzipped input:
```bash
python rank.py --candidates ../candidates.jsonl.gz --out NovaAI.csv
```

Fast mode (skip embeddings, pure rule-based, ~30s):
```bash
python rank.py --candidates ../candidates.jsonl --skip-embeddings
```

> **Note:** If re-running after a previous run, delete `embeddings_cache.npy`
> to force fresh embedding computation.

## Validate

```bash
python ../validate_submission.py NovaAI.csv
```

## File structure

```
solution/
├── rank.py           Main entry point — pipeline orchestration
├── config.py         All weights, thresholds, skill taxonomy, JD text
├── scorers.py        Five rule-based scoring functions
├── embeddings.py     Semantic similarity via sentence-transformers
├── honeypot.py       Impossible profile detection
├── reasoning.py      Per-candidate reasoning text generation
├── requirements.txt  Pinned Python dependencies
├── README.md         This file
├── PRD.md            Full product requirements & design document
└── NovaAI.csv        Final submission (100 rows, validated ✅)
```

## Runtime

| Mode | Time (CPU) |
|------|-----------|
| Full (with embeddings) | ~85 seconds |
| Rule-based only (`--skip-embeddings`) | ~30 seconds |
| Re-run with cached embeddings | ~40 seconds |

## Compute environment

- CPU only (no GPU)
- No external API calls during ranking
- All models run locally from HuggingFace cache
- Peak RAM: ~4 GB

## Scoring components

| Component | Weight | What it measures |
|-----------|--------|-----------------|
| Skills Match | 30% | AI/ML skill quality, duration, endorsements |
| Career Alignment | 28% | Title fit, trajectory, product vs services |
| Semantic Similarity | 18% | Embedding similarity to JD text |
| Experience Band | 12% | Years vs ideal range [5–9], elite signal boost |
| Behavioral Signals | 7% | Availability, recency, response rate |
| Education | 5% | Institution tier + field relevance |

## Key design decisions

- **Skills at front of embedding text** — guarantees skills land within the
  model's 512-token window (v3 fix)
- **BM25 dual-path pre-filter** — merges top-3K rule-based with top-2K
  BM25-based candidates to avoid missing semantically strong profiles
- **Elite signal boost** — junior engineers (3–4.5 yrs) with GitHub ≥80 or
  elite assessments get experience penalty damped by 50%
- **Inactive safety cap** — candidates inactive >180 days penalised -0.20
  to prevent ghost candidates in Top 10
- **Parallel role detection** — honeypot check merges overlapping job
  intervals to avoid false-flagging concurrent roles

See `PRD.md` for complete documentation.
