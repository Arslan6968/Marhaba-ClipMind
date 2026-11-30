"""Universal Content Classification Engine (12 Categories + Optimal Editing Preset Recommendation).
Infers content category from transcript semantics, dialogue turns, cut pacing, and visual structure.
Guides analysis and styling without locking the universal engine into rigid category silos.
"""
import re
from typing import List, Dict, Optional, Any

from ..schemas import (
    Transcript,
    ContentClassification,
    MultimodalDetectionReport,
    LanguageDetectionSpan,
    SpeakerTrackingSummary,
    QuranicPresenceReport,
)
from .arabic import is_arabic_ayat_text, ARABIC_BLOCK_RE
from .urdu import URDU_CHAR_RE

GENRE_LEXICON: Dict[str, set] = {
    "gaming": {
        "game", "gameplay", "kill", "killed", "died", "boss", "weapon", "level", "mission", "stream",
        "round", "glitch", "cheat", "speedrun", "gta", "minecraft", "fortnite", "valorant", "pubg",
        "cod", "match", "respawn", "spawn", "loot", "quest", "playthrough", "headshot", "noob", "pro",
        "clutch", "ace", "wipe", "squad", "lobby", "ranked", "chicken dinner", "1v4", "bot", "hacker",
        "mar gya", "khel", "goli", "dushman", "stage", "maro", "banda", "کھیل", "گیم", "کلچ", "گیم پلے"
    },
    "islamic": {
        "islam", "islamic", "allah", "quran", "hadith", "sunnah", "prophet", "muhammad", "nabi", "sahaba",
        "bayan", "tafseer", "seerah", "dua", "namaz", "salah", "ramzan", "ramadan", "jummah", "zakat",
        "hajj", "umrah", "iman", "taqwa", "sabr", "shukr", "rizq", "tawakkul", "akhirah", "jannah",
        "deen", "masjid", "mufti", "molana", "tariq jameel", "israr", "ayat", "surah",
        "اسلام", "قرآن", "حدیث", "سنت", "بیان", "تفسیر", "دعا", "نماز", "صبر", "رزق", "رمضان", "جمعہ", "دین"
    },
    "influencing": {
        "mindset", "motivation", "motivate", "discipline", "habit", "habits", "personal brand", "creator",
        "influencer", "followers", "growth", "success", "failure", "confidence", "stop doing", "truth is",
        "nobody tells you", "reality", "lesson", "value", "hustle", "consistency", "focus", "pov",
        "عادت", "کامیابی", "محنت", "اعتماد", "سوچ", "زندگی کا سبق", "kamyabi", "mehnat"
    },
    "movie_shot": {
        "movie", "film", "cinema", "cinematic", "scene", "trailer", "actor", "actress", "director",
        "script", "dialogue", "plot", "twist", "ending", "shot", "cinematography", "drama", "episode",
        "season", "thriller", "soundtrack", "action scene", "bollywood", "hollywood", "lollywood",
        "فلم", "سین", "ڈرامہ", "کردار", "اداکار", "کہانی"
    },
    "podcast": {
        "podcast", "episode", "guest", "welcome back", "welcome to", "host", "my guest",
        "show", "sponsor", "listener", "listeners", "conversation", "topic", "discussion",
        "guftagu", "khush amdeed", "mehman", "silsila", "پوڈکاسٹ", "گفتگو", "مہمان"
    },
    "interview": {
        "tell us", "how did you", "what made you", "your journey", "advice for", "in your career",
        "when did you start", "do you think", "what is your opinion", "apka tajruba", "ap bataiye",
        "kya waja thi", "apka mashwara", "انٹرویو", "تجربہ"
    },
    "tutorial": {
        "step by step", "click", "select", "install", "download", "settings", "timeline", "keyframe",
        "shortcut", "export", "import", "tab", "panel", "button", "software", "menu", "tool", "proxy",
        "tutorial", "how to", "demonstration", "screen", "drag", "drop", "render", "course", "class",
        "tareeqa", "بٹن", "کلک", "سیٹنگز", "ایڈیٹنگ", "ٹائم لائن", "کورس", "طریقہ"
    },
    "lecture_education": {
        "lecture", "concept", "example", "formula", "definition", "chapter", "learn", "study",
        "students", "professor", "teacher", "theorem", "explanation", "understand", "method",
        "science", "math", "code", "algorithm", "theory", "research", "history", "physics",
        "admission", "merit", "eligibility", "stipend", "seats", "scholarship", "university",
        "college", "medical", "nursing", "exam", "marks", "percentage", "closing", "criteria",
        "sabaq", "parhai", "samjhein", "misal", "سبق", "مثال", "سمجھیں", "علم", "داخلہ", "میرٹ", "تعلیم", "طلباء"
    },
    "speech_presentation": {
        "ladies and gentlemen", "audience", "stage", "keynote", "presentation", "slide", "today i want",
        "thank you for having me", "conference", "summit", "vision", "future", "believe", "dream",
        "khawateen", "hazrat", "تقرير", "خطاب"
    },
    "news_discussion": {
        "breaking", "news", "report", "headline", "government", "economy", "policy", "election",
        "crisis", "update", "press", "journalist", "official", "statement", "analysis",
        "khabar", "siyasi", "حکومت", "خبر", "معیشت", "رپورٹ"
    },
    "debate_conversation": {
        "disagree", "agree", "argument", "point", "debate", "counter", "wrong", "prove",
        "evidence", "fact", "actually", "listen to me", "hold on", "wait a second",
        "ikhtilaf", "bahas", "دلیل", "بحث", "اختلاف"
    },
    "documentary": {
        "century", "empire", "civilization", "discovered", "ancient", "documentary", "era",
        "expedition", "mystery", "archive", "origins", "documented", "historian",
        "tareekh", "تاریخ", "تحقیق"
    },
    "vlog": {
        "morning", "routine", "travel", "vlog", "today we are", "going to", "hotel", "flight",
        "food", "camera", "day in my life", "guys", "arrived", "explore",
        "safar", "سفر", "ولاگ"
    },
    "sports": {
        "match", "goal", "score", "tournament", "cricket", "football", "run", "runs", "wicket",
        "wickets", "champion", "trophy", "cup", "athlete", "highlights", "six", "boundary",
        "penalty", "striker", "ball", "stadium", "fifa", "ipl", "psl", "t20", "over", "innings",
        "میچ", "کھلاڑی", "گول", "وکٹ", "کرکٹ", "فٹبال"
    },
    "business": {
        "startup", "revenue", "marketing", "sales", "product", "profit", "investment", "investor",
        "crypto", "trading", "stocks", "launch", "ecommerce", "e-commerce", "b2b", "roi", "customer",
        "brand", "market", "pricing", "valuation", "business model", "scale",
        "کاروبار", "کمائی", "انویسٹمنٹ", "منافع", "مارکیٹنگ"
    },
    "music_performance": {
        "song", "music", "live performance", "acoustic", "guitar", "piano", "vocals", "cover",
        "album", "concert", "singer", "beat", "melody", "chords", "track", "remix", "tune",
        "گانا", "موسیقی", "آواز", "گٹار", "سر"
    },
    "motivational": {
        "motivate", "motivation", "motivational", "dream", "discipline", "never give up",
        "inspire", "inspiration", "hard work", "struggle", "courage", "mindset", "success",
        "believe in yourself", "stand up", "champion", "focus", "destiny",
        "جذبہ", "حوصلہ", "ہمت", "کامیابی کا سفر", "محنت"
    },
    "entertainment": {
        "reaction", "react", "drama", "scandal", "look at this", "insane", "crazy", "hilarious",
        "prank", "challenge", "exposed", "comedy", "funny", "meme", "roast",
        "dekho", "ye dekhein", "hairat", "مذاق", "دیکھو", "کمال"
    },
}

INTENT_LEXICON: Dict[str, set] = {
    "educational": {"learn", "concept", "understand", "study", "formula", "step", "tutorial", "method", "teach", "why", "how to"},
    "religious": {"allah", "quran", "sunnah", "prophet", "namaz", "dua", "islam", "hadith", "sabr", "akhirah", "taqwa"},
    "entertainment": {"funny", "crazy", "prank", "hilarious", "joke", "meme", "laugh", "challenge", "comedy", "react"},
    "inspirational": {"dream", "never give up", "discipline", "believe", "inspire", "courage", "success", "mindset", "struggle"},
    "storytelling": {"story", "happened", "once upon", "then he", "remember when", "kahani", "ek dafa", "years ago", "event"},
    "promotional": {"buy", "discount", "offer", "link in bio", "subscribe", "coupon", "limited time", "download now", "order"},
    "discussion": {"podcast", "interview", "opinion", "agree", "disagree", "topic", "guest", "conversation", "perspective"},
    "news": {"breaking", "report", "headline", "government", "update", "official", "statement", "crisis", "khabar"},
    "emotional": {"heartbreaking", "cry", "tears", "sad", "emotional", "touching", "feelings", "pain", "dard", "ehsas"},
    "dramatic": {"plot", "twist", "reveal", "danger", "shocking", "intense", "climax", "suddenly", "hairat"},
}

PRESET_MAP = {
    "podcast": "podcast",
    "interview": "podcast",
    "debate_conversation": "podcast",
    "lecture_education": "educational",
    "tutorial": "educational",
    "speech_presentation": "clean",
    "motivational": "clean",
    "documentary": "clean",
    "news_discussion": "clean",
    "sports": "dynamic",
    "business": "educational",
    "music_performance": "clean",
    "gaming": "gaming",
    "islamic": "islamic",
    "influencing": "social_media",
    "movie_shot": "cinematic",
    "vlog": "dynamic",
    "entertainment": "dynamic",
    "general": "social_media",
}


def _tokenize(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"\w+", text, flags=re.U) if len(w) >= 2]


def _detect_languages_in_segments(segments: List[Any], primary_lang: str) -> List[LanguageDetectionSpan]:
    """Scans transcript segments to detect language shifts and code-switching spans."""
    spans: List[LanguageDetectionSpan] = []
    if not segments:
        return spans

    for s in segments:
        text = getattr(s, "text", "") or ""
        lang = primary_lang
        conf = 0.8
        if is_arabic_ayat_text(text):
            lang = "ar"
            conf = 0.95
        elif URDU_CHAR_RE.search(text):
            lang = "ur"
            conf = 0.9
        elif re.search(r"^[a-zA-Z0-9\s.,!?'\"-]+$", text) and len(text.strip()) > 3:
            lang = "en"
            conf = 0.85
        
        spans.append(LanguageDetectionSpan(
            language=lang,
            start=float(getattr(s, "start", 0.0)),
            end=float(getattr(s, "end", 0.0)),
            confidence=conf,
            sample_text=text[:60],
        ))
    return spans


def generate_multimodal_detection_report(
    transcript: Transcript,
    cuts: List[float],
    duration: float,
    has_facecam: bool = False,
    speaker_count: int = 1,
) -> MultimodalDetectionReport:
    """Performs unified multimodal analysis across categories, intents, languages, speakers, and visuals."""
    full_text = transcript.full_text.lower()
    tokens = set(_tokenize(full_text))

    # 1. Category scoring
    scores: Dict[str, float] = {k: 0.0 for k in GENRE_LEXICON}
    scores["general"] = 1.0

    for genre, keywords in GENRE_LEXICON.items():
        for kw in keywords:
            if " " in kw:
                if kw in full_text:
                    scores[genre] += 2.5
            elif kw in tokens:
                scores[genre] += 2.0

    segments = transcript.segments
    q_count = sum(1 for s in segments if getattr(s, "text", "").strip().endswith(("?", "؟")))
    turn_count = sum(1 for s in segments if getattr(s, "speaker_turn", False))
    q_ratio = q_count / max(1, len(segments))
    turn_ratio = turn_count / max(1, len(segments))

    if q_ratio > 0.16:
        scores["interview"] += 3.5
        scores["podcast"] += 2.0
    elif q_ratio > 0.08:
        scores["interview"] += 1.5
        scores["podcast"] += 1.5

    if speaker_count >= 2 or turn_ratio > 0.25:
        scores["podcast"] += 2.5
        scores["news_discussion"] += 2.0
        scores["interview"] += 1.5

    dur_min = max(0.5, duration / 60.0)
    cuts_per_min = len(cuts) / dur_min
    if cuts_per_min > 12.0:
        scores["gaming"] += 2.0
        scores["entertainment"] += 2.5
        scores["vlog"] += 1.5
        if not has_facecam and cuts_per_min > 18.0:
            scores["movie_shot"] += 2.2
    elif cuts_per_min < 3.0:
        scores["lecture_education"] += 1.5
        scores["islamic"] += 1.2
        scores["podcast"] += 1.5
        scores["motivational"] += 1.5

    if has_facecam:
        scores["gaming"] += 4.5
        scores["entertainment"] += 1.5

    # Check Quranic presence from segments
    ayat_segments = [s for s in segments if is_arabic_ayat_text(getattr(s, "text", ""))]
    quranic_detected = len(ayat_segments) > 0 or scores.get("islamic", 0) > 4.0
    quran_conf = min(1.0, len(ayat_segments) * 0.35 + (0.3 if scores.get("islamic", 0) > 3.0 else 0.0))
    if quranic_detected:
        scores["islamic"] += len(ayat_segments) * 3.0

    # Normalize category scores
    total_score = sum(scores.values())
    cat_conf = {k: round(v / max(1.0, total_score), 3) for k, v in sorted(scores.items(), key=lambda x: -x[1])[:6]}
    sorted_genres = [k for k, _ in sorted(scores.items(), key=lambda x: -x[1])]
    primary_category = sorted_genres[0] if scores[sorted_genres[0]] >= 2.0 else "general"
    secondary_categories = [g for g in sorted_genres[1:4] if scores[g] >= 2.0]

    # 2. Intent scoring
    intent_scores: Dict[str, float] = {}
    for intent, kws in INTENT_LEXICON.items():
        hit = sum(1 for kw in kws if kw in full_text or kw in tokens)
        if hit > 0:
            intent_scores[intent] = round(min(1.0, hit * 0.25), 2)
    sorted_intents = [k for k, _ in sorted(intent_scores.items(), key=lambda x: -x[1])]
    if not sorted_intents:
        sorted_intents = ["educational" if primary_category in ("lecture_education", "tutorial") else "entertainment"]

    # 3. Language & code-switching
    primary_lang = getattr(transcript, "language", "en") or "en"
    lang_spans = _detect_languages_in_segments(segments, primary_lang)

    # 4. Speaker tracking
    active_ratio = min(1.0, max(0.2, 1.0 - (turn_count * 0.05)))
    speaker_tracking = SpeakerTrackingSummary(
        speaker_count=max(speaker_count, 2 if turn_count >= 3 else 1),
        turn_count=turn_count,
        active_speaker_ratio=active_ratio,
        facecam_present=has_facecam,
    )

    # 5. Visual pacing & audio energy
    pacing = "medium"
    if cuts_per_min > 15.0:
        pacing = "dynamic"
    elif cuts_per_min > 8.0:
        pacing = "fast"
    elif cuts_per_min < 3.0:
        pacing = "slow"

    audio_energy = "high" if cuts_per_min > 12.0 or has_facecam else "medium"

    q_report = QuranicPresenceReport(
        detected=quranic_detected,
        confidence=quran_conf,
        evidence=[getattr(s, "text", "")[:40] for s in ayat_segments[:3]],
        suppress_captions=quranic_detected,
        suppress_music=quranic_detected,
    )

    return MultimodalDetectionReport(
        primary_category=primary_category,
        secondary_categories=secondary_categories,
        category_confidence=cat_conf,
        primary_language=primary_lang,
        language_confidence=getattr(transcript, "language_probability", 1.0) or 0.9,
        detected_languages=lang_spans,
        content_intents=sorted_intents[:3],
        intent_confidence=intent_scores,
        speaker_tracking=speaker_tracking,
        quranic_presence=q_report,
        visual_pacing=pacing,
        audio_energy_level=audio_energy,
        overall_confidence=cat_conf.get(primary_category, 0.7),
        notes=[f"Detected {len(ayat_segments)} Arabic/Quranic segment(s)"] if ayat_segments else [],
    )


def classify_content(transcript: Transcript, cuts: List[float], duration: float,
                     has_facecam: bool = False, speaker_count: int = 1) -> ContentClassification:
    """Classifies video across 16 categories and generates a full MultimodalDetectionReport."""
    report = generate_multimodal_detection_report(
        transcript=transcript,
        cuts=cuts,
        duration=duration,
        has_facecam=has_facecam,
        speaker_count=speaker_count,
    )

    top_genre = report.primary_category
    confidence = report.category_confidence.get(top_genre, 0.5)
    rec_preset = PRESET_MAP.get(top_genre, "clean")

    dur_min = max(0.5, duration / 60.0)
    cuts_per_min = len(cuts) / dur_min
    rationale = (
        f"Classified as '{top_genre.replace('_', ' ')}' ({confidence:.0%} confidence) "
        f"from vocabulary cues, dialogue turns ({report.speaker_tracking.turn_count}), "
        f"intents ({', '.join(report.content_intents)}), and visual pacing ({cuts_per_min:.1f} cuts/min)."
    )

    return ContentClassification(
        genre=top_genre,
        confidence=confidence,
        recommended_preset=rec_preset,
        genre_scores={k: round(v, 2) for k, v in report.category_confidence.items()},
        secondary_genres=report.secondary_categories,
        detection_report=report,
        rationale=rationale,
    )
