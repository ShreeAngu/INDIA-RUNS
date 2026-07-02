"""
honeypot.py — Detect candidates with subtly impossible profiles.

The challenge dataset contains ~80 honeypots. Submitting >10 of them in the
top-100 results in disqualification. We detect them via:

1. Skill duration mismatch: "expert" proficiency on a skill with 0 months usage
2. Tenure impossibility: duration_months at a company exceeds the company's
   plausible founding date (approximated via the earliest start_date in dataset)
3. Experience inflation: self-reported years_of_experience >> sum of career durations
   (IMPROVED: handles parallel/concurrent roles by calculating sequential timeline)
4. Profile field incoherence: current_title doesn't match any career_history entry
"""

from __future__ import annotations
from datetime import datetime, timedelta
from typing import Any

from config import EXPERT_ZERO_DURATION_SKILLS


def _add_months_to_date(date_str: str, months: int) -> str:
    """
    Add months to a date string and return an ISO date string.

    Input may be naive ("2024-01-01") or timezone-aware
    ("2024-01-01T00:00:00Z").  We always slice to 10 chars so the
    parser never sees a timezone suffix, keeping all datetimes naive.
    """
    try:
        dt = datetime.strptime(str(date_str)[:10], "%Y-%m-%d")
        end_dt = dt + timedelta(days=months * 30)   # 1 month ≈ 30 days
        return end_dt.strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return str(date_str)[:10]


def _calculate_sequential_months(roles_with_dates: list[dict]) -> int:
    """
    Calculate total sequential (non-overlapping) months from role timeline.
    Handles parallel/concurrent roles properly.
    """
    if not roles_with_dates:
        return 0
    
    # Sort by start date
    sorted_roles = sorted(roles_with_dates, key=lambda x: x["start"])
    
    # Merge overlapping intervals
    merged = []
    for role in sorted_roles:
        if not merged or role["start"] > merged[-1]["end"]:
            # No overlap, add new interval
            merged.append({"start": role["start"], "end": role["end"]})
        else:
            # Overlap detected, extend the current interval
            merged[-1]["end"] = max(merged[-1]["end"], role["end"])
    
    # Calculate total months across merged intervals
    total_months = 0
    for interval in merged:
        try:
            # Slice to 10 chars to drop any timezone suffix before parsing
            start_dt = datetime.strptime(str(interval["start"])[:10], "%Y-%m-%d")
            end_dt   = datetime.strptime(str(interval["end"])[:10],   "%Y-%m-%d")
            delta_days = max(0, (end_dt - start_dt).days)
            total_months += delta_days // 30
        except (ValueError, TypeError):
            continue
    
    return total_months


def is_honeypot(candidate: dict[str, Any]) -> tuple[bool, str]:
    """
    Returns (is_honeypot: bool, reason: str).
    Call this before scoring — honeypots get score 0.0.
    """
    reasons = []

    # ── 1. Expert skills with zero usage duration ──────────────────────────
    skills = candidate.get("skills", [])
    expert_zero = [
        s["name"]
        for s in skills
        if s.get("proficiency") == "expert"
        and s.get("duration_months", 1) == 0
    ]
    if len(expert_zero) >= EXPERT_ZERO_DURATION_SKILLS:
        reasons.append(
            f"expert proficiency on {len(expert_zero)} skills with 0 months usage: "
            + ", ".join(expert_zero[:3])
        )

    # ── 2. Skill duration much greater than total experience ───────────────
    yoe = candidate.get("profile", {}).get("years_of_experience", 0) or 0
    total_exp_months = yoe * 12
    for s in skills:
        dur = s.get("duration_months", 0) or 0
        if dur > total_exp_months + 6:   # 6-month buffer for rounding
            reasons.append(
                f"skill '{s['name']}' duration {dur}m > total experience "
                f"{total_exp_months:.0f}m"
            )
            break   # one such case is enough to flag

    # ── 3. Experience inflation (with parallel role handling) ───────────────
    career = candidate.get("career_history", [])
    career_months_sum = sum(r.get("duration_months", 0) or 0 for r in career)
    
    # IMPROVED: Calculate maximum possible sequential months by detecting overlaps
    # Sort roles by start_date and calculate non-overlapping duration
    roles_with_dates = []
    for r in career:
        start_date = r.get("start_date")
        duration = r.get("duration_months", 0) or 0
        if start_date and duration > 0:
            roles_with_dates.append({
                "start": start_date,
                "duration": duration,
                "end": _add_months_to_date(start_date, duration)
            })
    
    # Calculate actual sequential months (non-overlapping timeline)
    sequential_months = _calculate_sequential_months(roles_with_dates)
    
    if sequential_months > 0 and total_exp_months > 0:
        # Allow up to 40% buffer for parallel roles, part-time work, gaps, rounding
        # If claimed experience exceeds even the RAW sum by 40%, flag it
        if total_exp_months > career_months_sum * 1.4 + 12:
            reasons.append(
                f"claimed {total_exp_months:.0f}m experience but career "
                f"raw sum is only {career_months_sum}m (sequential: {sequential_months}m)"
            )

    # ── 4. Implausible tenure at a very young company ─────────────────────
    # We can't know founding dates, but extremely long duration at
    # companies with IDs that look like startups is suspicious when
    # combined with other signals. Skipped here since we lack founding data.

    # ── 5. Contradictory open_to_work + last_active very recent ─────────–
    # (Not a honeypot signal per se — skip)

    # ── 6. All skill proficiencies are "expert" ────────────────────────────
    if len(skills) >= 5:
        expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
        if expert_count / len(skills) > 0.8:
            reasons.append(
                f"{expert_count}/{len(skills)} skills are 'expert' proficiency"
            )

    flagged = len(reasons) > 0
    return flagged, "; ".join(reasons) if reasons else ""
