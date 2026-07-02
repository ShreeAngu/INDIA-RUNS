@echo off
cd /d "%~dp0"
echo Working in: %CD%
echo.

echo Step 1: Initialising git repo...
git init

echo.
echo Step 2: Setting git identity (edit if needed)...
git config user.email "novaai@hackathon.com"
git config user.name "NovaAI"

echo.
echo Step 3: Staging all files...
git add .

echo.
echo Step 4: Current status...
git status

echo.
echo Step 5: Creating initial commit...
git commit -m "NovaAI v3.1 - Redrob Hackathon submission

Hybrid candidate ranking pipeline for Redrob AI challenge.

Architecture:
- Rule-based scoring (Skills 30%, Career 28%, Experience 12%, Education 5%, Signals 7%)
- BM25 dual-path pre-filtering (top 3K rule + top 2K semantic = ~3682 pool)
- Semantic embedding scoring with all-MiniLM-L6-v2 (18%)
- Honeypot detection with parallel-role timeline merging
- Grounded per-candidate reasoning generation

v3.1 improvements:
- Token window protection: skills placed first in embedding text
- Elite signal boost for junior engineers (GitHub>=80 or top assessments)
- Inactive candidate safety cap (-0.20 penalty for >180 days)
- Parallel role detection via interval merging in honeypot checker
- Type-safe skill_assessment_scores handling (isinstance guard)
- Timezone-aware date string hardening (str(s)[:10] strip)

Runtime: ~85s on CPU | Validation: passing | Top-1 score: 0.964"

echo.
echo Done! Repo is ready to push.
echo.
echo To push to GitHub:
echo   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
echo   git push -u origin main
echo.
pause
