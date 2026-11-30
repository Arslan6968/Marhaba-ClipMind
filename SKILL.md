---
name: marhaba-clipmind
description: Universal local-first AI video editor and clipping intelligence (8 GB RAM safe, zero paid APIs). Autonomous Editing Director across 16 genres (Islamic, Gaming, Influencer, Cinematic, Podcast, Education, etc.), 8 template families (30+ templates), Quranic Respect Guard with verified offline Tanzil matching, Urdu RTL / Roman Urdu / English captions, and instant remake.
---

# Marhaba ClipMind v6 — Universal AI Video Editor & Director

Run commands via: `python "SKILL_DIR\clipmind.py" <cmd> ...` (use `--compact` on CLI calls to save tokens).
Follow the guiding principle: **Understand First $\to$ Decide Second $\to$ Edit Third $\to$ Verify Last**.

---

## 1. Core Workflows
- **First use:** Run `python clipmind.py doctor` once per machine to check FFmpeg libass, yt-dlp, models, and RAM.
- **Workflow A (URL / Local File):**
  - If user intent is clear, run `clip` directly. If bare URL/file only, run `python clipmind.py probe "<URL>" --compact --json` and ask $\le 2$ short questions.
  - Command: `python clipmind.py clip "<URL_OR_PATH>" --intent "<GOAL>" --max-clips 4 --compact`
  - Remote URLs download audio first, then fetch only winning 1080p clip sections.
- **Workflow B (Creator / Trend Discovery):**
  - Never download a full channel. Run `python clipmind.py find "<CREATOR>" --sort hot --within week --count 6 --compact` or `trend "<CREATOR>" --count 8 --compact`, present picks, then run Workflow A.
- **Explore Styles & Templates:**
  - `python clipmind.py styles` displays all 8 template families (30+ production-grade templates) and legacy preset mappings.

---

## 2. Autonomous Intelligence & Editing Director

### A. Autonomous Multimodal Detection
ClipMind analyzes audio energy, transcript semantics, visual cuts, and face presence across **16 Categories**:
1. `islamic` (lectures, Quranic recitation, bayans, reminders)
2. `gaming` (gameplay, clutches, streamer reactions, speedruns)
3. `influencing` (personal brand, mindset, advice, viral hooks)
4. `podcast` (studio shows, multi-speaker interviews)
5. `interview` (1-on-1 Q&A, journeys, advice)
6. `lecture_education` (academic lessons, admissions, formulas)
7. `tutorial` (step-by-step software, UI demonstrations)
8. `motivational` (keynote speeches, bold quotes, inspiration)
9. `movie_shot` (cinematic scenes, film dialogue, dramatic twists)
10. `documentary` (history, civilizations, mysteries, archives)
11. `news_discussion` (breaking news, policy, analyst breakdown)
12. `vlog` (travel, daily routines, food, lifestyle)
13. `sports` (match highlights, goals, wickets, tournaments)
14. `business` (startups, marketing, sales, investing, SaaS)
15. `music_performance` (live acoustic, covers, vocals, concerts)
16. `entertainment` (comedy, memes, roasts, challenges)

### B. Autonomous Editing Director (`EditingPlan`)
Before rendering, the Director formulates a structured `EditingPlan`:
- Evaluates video category, user intent, speaker setup, visual framing, audio dynamics, and safety constraints.
- Selects optimal template from 8 families, defining typography, colors, layout mode, transitions, and audio policies.
- Formulates verified rationale for every decision.

---

## 3. Quranic Respect Guard (Specialized Subsystem)

Sacred Quranic recitation is treated with absolute reverence:
1. **Offline Verified Corpus Matching**: Transcribed Arabic phrases are matched against a normalized offline index of the Holy Qur'an to identify exact Surah and Ayah numbers without cloud APIs.
2. **Ayah Boundary Snapping**: If a clip starts or ends near an Ayah recitation boundary, the clip timestamps automatically expand to keep the complete Ayah intact. Never cuts divine words mid-verse.
3. **Respectful Caption Management**: To prevent distorted or hallucinated Whisper ASR words from being burned onto sacred verses, raw ASR captions are suppressed during recitation.
4. **Sanctity Overrides**: Forbids background music (BGM), sound effects (SFX), punch-in zooms, meme effects, and aggressive transitions over Quranic recitation. Enforces dignified emerald/gold palette and gentle fades.

---

## 4. Professional Template Library (8 Families, 30+ Templates)

- **Islamic Family (7 templates):** `islamic_elegant`, `islamic_minimal`, `quran_recitation`, `islamic_lecture`, `islamic_reminder`, `islamic_storytelling`, `islamic_educational`
- **Gaming Family (6 templates):** `gaming_highlights`, `gaming_reactions`, `gaming_competitive`, `gaming_funny`, `streamer_highlights`, `cinematic_gameplay`
- **Influencer Family (6 templates):** `modern_influencer`, `personal_branding`, `viral_talking_head`, `professional_advice`, `lifestyle_creator`, `storytelling_reel`
- **Movie / Cinematic Family (7 templates):** `cinematic_story`, `dramatic_scene`, `emotional_scene`, `action_scene`, `dialogue_scene`, `trailer_style`, `film_look`
- **Podcast Family (6 templates):** `podcast_split`, `dynamic_switcher`, `casual_conversation`, `deep_discussion`, `studio_interview`, `remote_podcast`
- **Educational Family (6 templates):** `step_by_step`, `concept_deep_dive`, `visual_slide`, `code_walkthrough`, `quick_fact`, `whiteboard_style`
- **Motivational Family (5 templates):** `keynote_speaker`, `cinematic_motivation`, `bold_quote`, `stage_speech`, `personal_reflection`
- **News Family (5 templates):** `breaking_news`, `studio_anchor`, `analyst_breakdown`, `field_report`, `community_opinion`

*Legacy Presets (`clean`, `dynamic`, `podcast`, `gaming`, `educational`, `social_media`, `islamic`, `cinematic`) remain fully supported as aliases.*

---

## 5. Visual Verification & Instant `remake`

1. Always inspect **`check_all.jpg`** (one composite covering all rendered clips) to verify visual framing, typography, and hook readability.
2. Fix hook, template, or language offline without re-downloading:
   `python clipmind.py remake "<OUT_DIR>" --clip 1 --preset modern_influencer --hook "Your *accent* hook" --compact`

---

## 6. Safety & Operational Constraints
- 100% local-first and CPU-safe (runs within 8 GB RAM using INT8 quantized Whisper).
- Zero paid cloud AI APIs; never bypass age-gates, logins, DRM, paywalls, or bot checks.
- Report output directory, verified `.mp4` files, `POSTING.md`, and `manifest.json` honestly.
