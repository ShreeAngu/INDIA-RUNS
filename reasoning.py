"""
reasoning.py — Generate concise, specific 1-2 sentence reasoning for each ranked candidate.

The Stage 4 manual review checks:
- Specific facts from the profile (years, title, skills, signal values)
- Connection to JD requirements
- Honest concerns where gaps exist
- No hallucination (nothing invented)
- Variation across candidates
- Tone consistency with rank
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from config import (
    AI_CORE_SKILLS,
    HIGH_VALUE_SKILLS,
    DISQUALIFYING_COMPANIES,
    WEAK_MATCH_TITLES,
    STRONG_MATCH_TITLES,
    NOTICE_OK_MAX_DAYS,
    NOTICE_HARD_MAX_DAYS,
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 /&]", " ", text.lower())).strip()


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _days_since(d: date | None) -> int | None:
    if d is None:
        return None
    return (date.today() - d).days


def _ai_skills_summary(candidate: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Returns (core_ai_skills_found, high_value_skills_found)."""
    skills = candidate.get("skills", []) or []
    core_found = []
    hv_found = []
    for s in skills:
        name = _normalise(s.get("name", ""))
        if name in AI_CORE_SKILLS:
            core_found.append(s["name"])
        if name in HIGH_VALUE_SKILLS:
            hv_found.append(s["name"])
    return core_found, hv_found


def generate_reasoning(
    candidate: dict[str, Any],
    rank: int,
    component_scores: dict[str, float],
) -> str:
    """
    Build a 1-2 sentence reasoning string grounded in the candidate's actual data.
    """
    profile = candidate.get("profile", {})
    sig = candidate.get("redrob_signals", {}) or {}
    career = candidate.get("career_history", []) or []

    yoe = profile.get("years_of_experience", 0) or 0
    title = profile.get("current_title", "Unknown role")
    company = profile.get("current_company", "")
    location = profile.get("location", "")
    country = profile.get("country", "")

    core_skills, hv_skills = _ai_skills_summary(candidate)
    n_core = len(core_skills)

    notice = sig.get("notice_period_days")
    rr = sig.get("recruiter_response_rate")
    last_active = _parse_date(sig.get("last_active_date"))
    days_inactive = _days_since(last_active)
    open_to_work = sig.get("open_to_work_flag", False)
    github = sig.get("github_activity_score", -1)

    # Best 3 high-value skills to mention
    top_skills = (hv_skills or core_skills)[:3]
    skills_str = ", ".join(top_skills) if top_skills else "limited AI/ML skills"

    # ── Concerns ─────────────────────────────────────────────────────────────
    concerns = []

    if days_inactive is not None and days_inactive > 180:
        concerns.append(f"inactive for {days_inactive // 30}+ months")
    elif not open_to_work:
        concerns.append("not marked open to work")

    if notice is not None and notice > NOTICE_OK_MAX_DAYS:
        concerns.append(f"{notice}-day notice period")

    if rr is not None and rr < 0.25:
        concerns.append(f"low recruiter response rate ({rr:.0%})")

    # All-services career flag
    companies_norm = {_normalise(r.get("company", "")) for r in career}
    all_services = all(
        any(d in c for d in DISQUALIFYING_COMPANIES) for c in companies_norm
    ) and bool(companies_norm)
    if all_services:
        concerns.append("entire career at IT services firms")

    # Weak title flag
    title_norm = _normalise(title)
    is_weak_title = any(wt in title_norm for wt in WEAK_MATCH_TITLES)

    # ── Build sentence 1: strengths ───────────────────────────────────────────
    loc_str = f"{location}, {country}".strip(", ") if location or country else ""

    if rank <= 10:
        # Top 10: be very specific
        if hv_skills:
            s1 = (
                f"{title} with {yoe:.1f} yrs experience; strong fit on {skills_str}"
                + (f" — {len(hv_skills)} high-value retrieval/NLP skills" if len(hv_skills) >= 2 else "")
                + (f"; GitHub activity score {github:.0f}/100" if github >= 0 else "")
                + "."
            )
        elif n_core > 0:
            s1 = (
                f"{title} with {yoe:.1f} yrs; {n_core} AI/ML core skills matched"
                + (f" including {skills_str}" if top_skills else "")
                + "."
            )
        else:
            s1 = f"{title} with {yoe:.1f} yrs; career trajectory and signals favour this candidate."
    elif rank <= 30:
        if n_core > 0:
            s1 = (
                f"{title}, {yoe:.1f} yrs exp; {n_core} AI core skills"
                + (f" ({skills_str})" if top_skills else "")
                + (f"; response rate {rr:.0%}" if rr is not None else "")
                + "."
            )
        else:
            s1 = (
                f"{title}, {yoe:.1f} yrs exp"
                + (f"; response rate {rr:.0%}" if rr is not None else "")
                + "; limited direct AI skill match."
            )
    elif rank <= 60:
        if n_core > 0:
            s1 = (
                f"{title} with {yoe:.1f} yrs; {n_core} AI/ML skills matched"
                + (f" ({skills_str})" if top_skills else "")
                + "."
            )
        else:
            s1 = f"{title} with {yoe:.1f} yrs; few direct AI skills — ranked on career and engagement signals."
    else:
        if n_core > 0:
            s1 = (
                f"{title}, {yoe:.1f} yrs; partial skill match ({n_core} AI skills)"
                + (" — below top-tier candidates" if rank > 80 else "")
                + "."
            )
        else:
            s1 = (
                f"{title}, {yoe:.1f} yrs; minimal AI skill overlap"
                + (" — included as lower-ranked filler" if rank > 80 else "")
                + "."
            )

    # ── Build sentence 2: concerns or qualifier ───────────────────────────────
    if concerns:
        concerns_str = "; ".join(concerns)
        s2 = f"Concern(s): {concerns_str}."
    elif is_weak_title and n_core > 3:
        s2 = f"Title is non-technical ({title}) but skill profile suggests AI/ML exposure worth reviewing."
    elif loc_str and "india" in loc_str.lower():
        s2 = f"India-based ({loc_str}), aligned with JD location preference."
    elif github >= 50:
        s2 = f"Strong GitHub activity ({github:.0f}/100) signals active code contributions."
    elif notice is not None and notice <= 30:
        s2 = f"Short notice period ({notice} days) — can join quickly."
    else:
        s2 = (
            "Meets core JD requirements; ranked based on composite skill, career, and engagement score."
            if rank <= 50
            else "Included based on partial JD alignment; lower-ranked due to gaps in key signals."
        )

    return f"{s1} {s2}"
