"""
config.py — Central configuration for all scoring weights, thresholds, and constants.
Tune these values to adjust ranking behaviour without touching core logic.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHALLENGE_DIR   = os.path.join(BASE_DIR, "..")
CANDIDATES_FILE = os.path.join(CHALLENGE_DIR, "candidates.jsonl")
CANDIDATES_GZ   = os.path.join(CHALLENGE_DIR, "candidates.jsonl.gz")
OUTPUT_FILE     = os.path.join(BASE_DIR, "NovaAI.csv")

# ─────────────────────────────────────────────────────────────────────────────
# Component weights  (must sum to 1.0)
# ─────────────────────────────────────────────────────────────────────────────
WEIGHT_SKILLS        = 0.30   # Skill match quality
WEIGHT_CAREER        = 0.28   # Career / title alignment
WEIGHT_EXPERIENCE    = 0.12   # Years of experience fit
WEIGHT_SEMANTIC      = 0.18   # Sentence-transformer JD similarity
WEIGHT_EDUCATION     = 0.05   # Institution tier + field relevance
WEIGHT_SIGNALS       = 0.07   # Behavioural signals modifier

assert abs(WEIGHT_SKILLS + WEIGHT_CAREER + WEIGHT_EXPERIENCE +
           WEIGHT_SEMANTIC + WEIGHT_EDUCATION + WEIGHT_SIGNALS - 1.0) < 1e-9, \
    "Component weights must sum to 1.0"

# ─────────────────────────────────────────────────────────────────────────────
# Experience band (years)
# ─────────────────────────────────────────────────────────────────────────────
EXP_IDEAL_MIN = 5.0
EXP_IDEAL_MAX = 9.0
EXP_HARD_MIN  = 3.0   # below this -> steep penalty
EXP_HARD_MAX  = 14.0  # above this -> slight penalty (over-qualified)

# ─────────────────────────────────────────────────────────────────────────────
# JD text used for semantic embedding similarity
# ─────────────────────────────────────────────────────────────────────────────
JD_TEXT = """
Senior AI Engineer — Founding Team at Redrob AI (Series A, Pune/Noida, India).

We need someone with deep technical depth in modern ML systems — embeddings,
retrieval, ranking, LLMs, fine-tuning — combined with a product-engineering
attitude to ship working systems fast.

Core requirements:
- Production experience with embeddings-based retrieval systems
  (sentence-transformers, OpenAI embeddings, BGE, E5, or similar)
- Production experience with vector databases or hybrid search infrastructure
  (Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS)
- Strong Python, real production code quality
- Hands-on experience designing evaluation frameworks for ranking systems
  (NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation)
- 5-9 years total, with 4-5 years in applied ML/AI roles at product companies
- Has shipped at least one end-to-end ranking, search, or recommendation system

Nice to have:
- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Learning-to-rank models (XGBoost or neural)
- NLP, information retrieval, RAG systems, transformer models
- Distributed systems, large-scale inference optimisation

Disqualifiers:
- Entire career at IT services / consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant)
- AI experience is only recent LangChain wrappers calling OpenAI
- Pure research background with no production deployment
- Primarily CV, speech, robotics without NLP/IR depth
- Senior IC who stopped writing production code in last 18 months
- Notice period above 90 days

Location: Pune, Noida (Hybrid) — Hyderabad, Mumbai, Delhi NCR also welcome.
"""

# ─────────────────────────────────────────────────────────────────────────────
# AI / ML core skill taxonomy
# ─────────────────────────────────────────────────────────────────────────────
AI_CORE_SKILLS = {
    # Retrieval & search (highest value for this JD)
    "embeddings", "vector search", "semantic search", "hybrid search",
    "rag", "retrieval augmented generation", "information retrieval",
    "bm25", "elasticsearch", "opensearch", "faiss", "pinecone", "weaviate",
    "qdrant", "milvus", "chroma", "annoy", "hnsw",
    # LLMs & NLP
    "llm", "large language model", "transformers", "bert", "gpt",
    "t5", "roberta", "sentence-transformers", "sentence transformers",
    "nlp", "natural language processing", "text classification",
    "named entity recognition", "ner", "question answering",
    "fine-tuning", "fine-tuning llms", "lora", "qlora", "peft",
    "rlhf", "instruction tuning",
    # Ranking & recommendation
    "ranking", "learning to rank", "reranking", "re-ranking",
    "recommendation system", "recommender system", "collaborative filtering",
    "ndcg", "mrr", "a/b testing",
    # ML fundamentals
    "machine learning", "deep learning", "neural networks",
    "pytorch", "tensorflow", "keras", "scikit-learn",
    "xgboost", "lightgbm", "gradient boosting",
    # MLOps / infra
    "mlflow", "weights & biases", "wandb", "kubeflow",
    "feature store", "model serving", "triton", "torchserve",
    "bentoml", "ray",
    # Python ecosystem
    "python", "numpy", "pandas", "scipy",
}

# Skills that strongly signal an AI/ML engineer for this specific JD
HIGH_VALUE_SKILLS = {
    "embeddings", "vector search", "semantic search", "rag",
    "retrieval augmented generation", "information retrieval",
    "faiss", "pinecone", "weaviate", "qdrant", "milvus",
    "sentence-transformers", "sentence transformers",
    "fine-tuning", "fine-tuning llms", "lora", "qlora",
    "ranking", "learning to rank", "ndcg", "nlp",
    "transformers", "bert", "llm", "large language model",
    "pytorch", "tensorflow",
}

# Skills indicating adjacent but not primary work — reduce confidence in AI claims
ADJACENT_SKILLS_CV_SPEECH = {
    "image classification", "object detection", "speech recognition",
    "tts", "text to speech", "computer vision", "gans",
    "reinforcement learning", "robotics",
}

# ─────────────────────────────────────────────────────────────────────────────
# Career scoring maps
# ─────────────────────────────────────────────────────────────────────────────

STRONG_MATCH_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "senior ml engineer",
    "staff ai engineer", "staff ml engineer",
    "principal ai engineer", "principal ml engineer",
    "lead ai engineer", "lead ml engineer",
    "nlp engineer", "search engineer", "ranking engineer",
    "applied scientist", "applied ml engineer",
    "ml scientist", "machine learning scientist",
    "data scientist", "senior data scientist",
    "staff data scientist", "principal data scientist",
    "research engineer", "ai researcher", "research scientist",
    "software engineer",     # ok if profile shows ML depth
    "backend engineer",      # ok if profile shows ML depth
    "full stack engineer",
    # Synonyms and variations
    "artificial intelligence engineer", "deep learning engineer",
    "mlops engineer", "ai/ml engineer", "ml/ai engineer",
}

MODERATE_MATCH_TITLES = {
    "data engineer", "analytics engineer",
    "software developer", "tech lead", "engineering manager",
    "platform engineer", "devops engineer", "cloud engineer",
    "junior ml engineer", "junior ai engineer",
}

WEAK_MATCH_TITLES = {
    "marketing manager", "operations manager", "hr manager",
    "accountant", "business analyst", "customer support",
    "sales executive", "graphic designer", "content writer",
    "project manager", "civil engineer", "mechanical engineer",
    "financial analyst", "product manager",
}

DISQUALIFYING_COMPANIES = {
    "tcs", "tata consultancy services",
    "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl",
    "tech mahindra", "mphasis",
}

# ─────────────────────────────────────────────────────────────────────────────
# Education tier weights
# ─────────────────────────────────────────────────────────────────────────────
EDUCATION_TIER_SCORE = {
    "tier_1": 1.0,
    "tier_2": 0.80,
    "tier_3": 0.55,
    "tier_4": 0.30,
    "unknown": 0.45,
}

RELEVANT_FIELDS = {
    "computer science", "cs", "artificial intelligence", "ai",
    "machine learning", "ml", "data science", "information technology",
    "software engineering", "electrical engineering",
    "electronics", "mathematics", "statistics",
    "information systems", "computer engineering",
}

# ─────────────────────────────────────────────────────────────────────────────
# Behavioral signal thresholds
# ─────────────────────────────────────────────────────────────────────────────
RECENCY_CUTOFF_DAYS    = 180
NOTICE_IDEAL_MAX_DAYS  = 30
NOTICE_OK_MAX_DAYS     = 90
NOTICE_HARD_MAX_DAYS   = 120
RESPONSE_RATE_GOOD     = 0.50
RESPONSE_RATE_POOR     = 0.20
INTERVIEW_RATE_GOOD    = 0.70
OFFER_ACCEPTANCE_FLOOR = 0.30

INDIA_LOCATION_BONUS   = 0.04
PREFERRED_CITIES = {
    "pune", "noida", "hyderabad", "mumbai", "delhi",
    "bengaluru", "bangalore", "gurgaon", "gurugram",
    "chennai", "kolkata", "delhi ncr",
}

# ─────────────────────────────────────────────────────────────────────────────
# Honeypot detection
# ─────────────────────────────────────────────────────────────────────────────
EXPERT_ZERO_DURATION_SKILLS = 3   # >= this many expert skills with 0 months -> honeypot

# ─────────────────────────────────────────────────────────────────────────────
# Sentence-transformer model
# ─────────────────────────────────────────────────────────────────────────────
import os as _os

_HF_CACHE = _os.path.expanduser(
    r"~\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2"
    r"\snapshots\c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
)

# Use local snapshot path if it exists, otherwise fall back to model name
EMBEDDING_MODEL = _HF_CACHE if _os.path.isdir(_HF_CACHE) else "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 512
EMBEDDING_CACHE_FILE = os.path.join(BASE_DIR, "embeddings_cache.npy")
CANDIDATE_IDS_CACHE  = os.path.join(BASE_DIR, "candidate_ids_cache.npy")

# ─────────────────────────────────────────────────────────────────────────────
# Runtime
# ─────────────────────────────────────────────────────────────────────────────
TOP_N       = 100    # final submission rows
PREFILTER_N = 5000   # candidates sent to embedding scorer after rule pass
