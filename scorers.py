"""
scorers.py — Individual scoring components.

Each scorer returns a float in [0.0, 1.0].
They are pure functions: same input always produces same output.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any

from config import (
    EXP_HARD_MAX,
    EXP_HARD_MIN,
    EXP_IDEAL_MAX,
    EXP_IDEAL_MIN,
    ADJACENT_SKILLS_CV_SPEECH,
    AI_CORE_SKILLS,
    HIGH_VALUE_SKILLS,
    DISQUALIFYING_COMPANIES,
    EDUCATION_TIER_SCORE,
    INDIA_LOCATION_BONUS,
    INTERVIEW_RATE_GOOD,
    MODERATE_MATCH_TITLES,
    NOTICE_HARD_MAX_DAYS,
    NOTICE_IDEAL_MAX_DAYS,
    NOTICE_OK_MAX_DAYS,
    OFFER_ACCEPTANCE_FLOOR,
    PREFERRED_CITIES,
    RECENCY_CUTOFF_DAYS,
    RELEVANT_FIELDS,
    RESPONSE_RATE_GOOD,
    RESPONSE_RATE_POOR,
    STRONG_MATCH_TITLES,
    WEAK_MATCH_TITLES,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 /&]", " ", text.lower())).strip()


def _parse_date(s: str | None) -> date | None:
    """
    Parse a date string to a naive date object.

    Handles both ISO formats that appear in hackathon datasets:
      - Naive:           "2024-01-01"
      - Timezone-aware:  "2024-01-01T00:00:00Z" / "2024-01-01T00:00:00+05:30"

    All timezone info is stripped immediately so comparisons with
    date.today() never raise a TypeError (naive vs aware mismatch).
    """
    if not s:
        return None
    try:
        # Always slice to first 10 chars ("YYYY-MM-DD") — drops any
        # time component or timezone suffix before parsing.
        return datetime.strptime(str(s)[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _days_since(d: date | None, reference: date | None = None) -> int | None:
    if d is None:
        return None
    ref = reference or date.today()
    return (ref - d).days


# ─────────────────────────────────────────────────────────────────────────────
# 1. Skills scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_skills(candidate: dict[str, Any]) -> float:
    """
    Evaluates skill match quality.

    Strategy:
    - Count AI core skills matched (weighted by proficiency)
    - Bonus for high-value skills specific to this JD
    - Trust multiplier: endorsements + duration
    - Penalty for pure CV/speech-only profile when AI skills are claimed
    - Penalise keyword stuffing: skills with 0 duration_months get 50% weight

    Returns 0.0–1.0
    """
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0

    PROFICIENCY_WEIGHT = {
        "beginner": 0.20,
        "intermediate": 0.55,
        "advanced": 0.85,
        "expert": 1.00,
    }

    total_score = 0.0
    high_value_count = 0
    adjacent_count = 0
    ai_core_count = 0

    for skill in skills:
        name_norm = _normalise(skill.get("name", ""))
        prof = skill.get("proficiency", "beginner")
        duration = skill.get("duration_months") or 0
        endorsements = skill.get("endorsements", 0) or 0

        # Keyword-stuffer penalty: claimed skill with no usage months
        duration_factor = 1.0 if duration > 6 else (0.5 if duration > 0 else 0.3)

        # Endorsement trust: small log boost
        endorse_factor = min(1.0, 0.7 + 0.1 * math.log1p(endorsements))

        if name_norm in AI_CORE_SKILLS:
            ai_core_count += 1
            pw = PROFICIENCY_WEIGHT.get(prof, 0.5)
            skill_score = pw * duration_factor * endorse_factor
            total_score += skill_score

            if name_norm in HIGH_VALUE_SKILLS:
                high_value_count += 1
                total_score += 0.15 * skill_score   # extra boost

        if name_norm in ADJACENT_SKILLS_CV_SPEECH:
            adjacent_count += 1

    # Penalise profiles that are purely CV/speech/robotics (wrong domain)
    if adjacent_count > 0 and ai_core_count == 0:
        return 0.05

    # Normalise to [0, 1] — 8+ core skills at advanced/expert ~ 1.0
    normalised = min(1.0, total_score / 8.0)

    # Small bonus for having assessment scores in AI skills
    # Guard: must be a non-empty dict — reject lists, nested objects, None
    raw_assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores")
    assessments = raw_assessments if isinstance(raw_assessments, dict) else {}
    if assessments:
        try:
            avg_assessment = sum(assessments.values()) / len(assessments)
            normalised = min(1.0, normalised + 0.05 * (avg_assessment / 100.0))
        except (TypeError, ZeroDivisionError):
            pass  # malformed values — skip bonus silently

    return round(normalised, 4)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Career / title scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_career(candidate: dict[str, Any]) -> float:
    """
    Evaluates career trajectory alignment with the JD.

    Key signals:
    - Current title match (strong/moderate/weak)
    - Past titles in AI/ML roles (trajectory)
    - Entire career at disqualifying services companies
    - Career descriptions mentioning key JD concepts
    - Product company vs services company mix
    - Recency: most-recent role counts more

    Returns 0.0–1.0
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", []) or []

    current_title_norm = _normalise(profile.get("current_title", ""))
    all_companies_norm = {_normalise(r.get("company", "")) for r in career}

    # ── Disqualifier: 100% career at services firms ─────────────────────────
    non_disq_companies = [
        c for c in all_companies_norm
        if not any(d in c for d in DISQUALIFYING_COMPANIES)
    ]
    services_fraction = 1.0 - (len(non_disq_companies) / max(len(all_companies_norm), 1))
    if services_fraction >= 1.0:
        return 0.05   # entire career at IT services -> strong disqualifier

    # ── Title score ──────────────────────────────────────────────────────────
    def _title_score(title_norm: str) -> float:
        for t in STRONG_MATCH_TITLES:
            if t in title_norm:
                return 1.0
        for t in MODERATE_MATCH_TITLES:
            if t in title_norm:
                return 0.55
        for t in WEAK_MATCH_TITLES:
            if t in title_norm:
                return 0.05
        return 0.35   # unknown title — neutral

    current_title_score = _title_score(current_title_norm)

    # ── Career history description quality ───────────────────────────────────
    JD_KEYWORDS = {
        "embedding", "vector", "retrieval", "ranking", "recommendation",
        "nlp", "language model", "llm", "fine-tun", "search",
        "pytorch", "tensorflow", "transformer", "bert",
        "production", "deployed", "shipped", "a/b test",
        "ndcg", "mrr", "evaluation", "inference",
        "rag", "pinecone", "faiss", "weaviate",
    }

    desc_scores = []
    for i, role in enumerate(career):
        title_norm = _normalise(role.get("title", ""))
        desc = _normalise(role.get("description", ""))
        matches = sum(1 for kw in JD_KEYWORDS if kw in desc)
        # Recency decay: most recent role counts 100%, older ones decay
        recency_weight = 1.0 / (1.0 + i * 0.3)
        ts = _title_score(title_norm)
        desc_score = min(1.0, matches / 6.0)
        desc_scores.append(recency_weight * (0.5 * ts + 0.5 * desc_score))

    career_depth_score = (
        sum(desc_scores) / len(desc_scores) if desc_scores else 0.0
    )

    # ── Product company bonus ─────────────────────────────────────────────────
    product_company_bonus = 0.05 if non_disq_companies else 0.0

    # ── Combine ──────────────────────────────────────────────────────────────
    combined = (
        0.45 * current_title_score
        + 0.45 * career_depth_score
        + 0.10 * (1.0 - services_fraction)
        + product_company_bonus
    )
    return round(min(1.0, combined), 4)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Experience scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_experience(candidate: dict[str, Any]) -> float:
    """
    Maps years_of_experience onto a 0-1 score using the JD band [5, 9].
    Outside the ideal band: smooth penalty. Too junior or too senior both lose.
    
    CONDITIONAL BOOST: If a candidate is under 4 years but has elite signals
    (GitHub activity >80 or advanced skill assessments), we damp the junior 
    penalty by 50% to avoid losing brilliant young engineers.
    """
    yoe = candidate.get("profile", {}).get("years_of_experience") or 0.0

    if EXP_IDEAL_MIN <= yoe <= EXP_IDEAL_MAX:
        return 1.0

    # Check for elite signals that justify experience boost
    signals = candidate.get("redrob_signals", {}) or {}
    github_score = signals.get("github_activity_score") or 0

    # Guard: skill_assessment_scores must be a plain dict
    raw_assessments = signals.get("skill_assessment_scores")
    assessments = raw_assessments if isinstance(raw_assessments, dict) else {}
    try:
        avg_assessment = sum(assessments.values()) / len(assessments) if assessments else 0
    except (TypeError, ZeroDivisionError):
        avg_assessment = 0

    has_elite_signals = (github_score >= 80) or (avg_assessment >= 85 and len(assessments) >= 3)

    if yoe < EXP_HARD_MIN:
        # Very junior — steep drop
        base_score = max(0.0, 0.3 * yoe / EXP_HARD_MIN)
        if has_elite_signals and yoe >= 3.0:
            # Damp penalty by 50% for brilliant young engineers (3-4 years with elite signals)
            base_score = min(1.0, base_score * 1.5)
        return round(base_score, 4)

    if yoe < EXP_IDEAL_MIN:
        # Slightly under — linear ramp
        base_score = 0.3 + 0.7 * (yoe - EXP_HARD_MIN) / (EXP_IDEAL_MIN - EXP_HARD_MIN)
        if has_elite_signals:
            # Boost junior candidates with elite signals closer to ideal band
            base_score = min(1.0, base_score + 0.15)
        return round(base_score, 4)

    if yoe <= EXP_HARD_MAX:
        # Slightly over — gentle decline
        return round(1.0 - 0.3 * (yoe - EXP_IDEAL_MAX) / (EXP_HARD_MAX - EXP_IDEAL_MAX), 4)

    # Very over-qualified
    return round(max(0.2, 0.7 - 0.05 * (yoe - EXP_HARD_MAX)), 4)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Education scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_education(candidate: dict[str, Any]) -> float:
    """
    Evaluates institution tier and field of study relevance.
    Only weights the highest-tier degree found.
    """
    education = candidate.get("education", []) or []
    if not education:
        return 0.30   # no education listed — small baseline

    best_tier_score = 0.0
    field_bonus = 0.0

    for edu in education:
        tier = edu.get("tier", "unknown")
        tier_score = EDUCATION_TIER_SCORE.get(tier, 0.45)
        if tier_score > best_tier_score:
            best_tier_score = tier_score

        field = _normalise(edu.get("field_of_study", ""))
        if any(rf in field for rf in RELEVANT_FIELDS):
            field_bonus = max(field_bonus, 0.15)

    return round(min(1.0, best_tier_score + field_bonus), 4)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Behavioural signals scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_signals(candidate: dict[str, Any]) -> float:
    """
    Converts 23 Redrob behavioral signals into a 0-1 modifier.

    This is used as an availability/engagement multiplier:
    a perfect-skill candidate who is inactive or unresponsive
    gets down-weighted because they cannot actually be hired.
    """
    sig = candidate.get("redrob_signals", {}) or {}
    score = 0.5   # baseline — neutral

    today = date.today()

    # ── Open to work ──────────────────────────────────────────────────────
    if sig.get("open_to_work_flag"):
        score += 0.08
    else:
        score -= 0.10

    # ── Recency of activity ───────────────────────────────────────────────
    last_active = _parse_date(sig.get("last_active_date"))
    days_inactive = _days_since(last_active, today)
    if days_inactive is not None:
        if days_inactive <= 30:
            score += 0.08
        elif days_inactive <= 90:
            score += 0.04
        elif days_inactive <= RECENCY_CUTOFF_DAYS:
            score -= 0.03
        else:
            score -= 0.12   # inactive >6 months — probably not available
            
            # SAFETY CAP: Candidates inactive >180 days should never reach top-10
            # even with perfect skills. We'll apply this cap at the final scoring
            # level by storing a flag. For now, apply strong penalty here.
            score -= 0.08  # additional penalty for very long inactivity

    # ── Recruiter response rate ────────────────────────────────────────────
    rr = sig.get("recruiter_response_rate")
    if rr is not None:
        if rr >= RESPONSE_RATE_GOOD:
            score += 0.07
        elif rr <= RESPONSE_RATE_POOR:
            score -= 0.07

    # ── Notice period ─────────────────────────────────────────────────────
    notice = sig.get("notice_period_days")
    if notice is not None:
        if notice <= NOTICE_IDEAL_MAX_DAYS:
            score += 0.06
        elif notice <= NOTICE_OK_MAX_DAYS:
            score += 0.02
        elif notice <= NOTICE_HARD_MAX_DAYS:
            score -= 0.05
        else:
            score -= 0.12   # >120 days notice — heavy penalty

    # ── Interview completion rate ─────────────────────────────────────────
    icr = sig.get("interview_completion_rate")
    if icr is not None:
        if icr >= INTERVIEW_RATE_GOOD:
            score += 0.04
        elif icr < 0.4:
            score -= 0.05

    # ── Offer acceptance rate (skip if -1 = no history) ───────────────────
    oar = sig.get("offer_acceptance_rate")
    if oar is not None and oar >= 0:
        if oar >= 0.7:
            score += 0.03
        elif oar < OFFER_ACCEPTANCE_FLOOR:
            score -= 0.04

    # ── GitHub activity (production code signal) ─────────────────────────
    github = sig.get("github_activity_score")
    if github is not None and github >= 0:
        score += 0.06 * (github / 100.0)

    # ── Profile completeness ──────────────────────────────────────────────
    completeness = sig.get("profile_completeness_score", 50) or 50
    if completeness >= 80:
        score += 0.03
    elif completeness < 40:
        score -= 0.03

    # ── Verification signals ──────────────────────────────────────────────
    if sig.get("verified_email"):
        score += 0.02
    if sig.get("verified_phone"):
        score += 0.02

    # ── Recruiter interest (saved / views) ───────────────────────────────
    saved = sig.get("saved_by_recruiters_30d", 0) or 0
    score += min(0.04, 0.01 * saved)

    # ── Location ─────────────────────────────────────────────────────────
    profile = candidate.get("profile", {})
    location = _normalise(profile.get("location", "") + " " + profile.get("country", ""))
    if profile.get("country", "").lower() == "india":
        if any(city in location for city in PREFERRED_CITIES):
            score += INDIA_LOCATION_BONUS
        else:
            score += INDIA_LOCATION_BONUS * 0.5   # India but not ideal city
    if sig.get("willing_to_relocate"):
        score += 0.02

    return round(max(0.0, min(1.0, score)), 4)
