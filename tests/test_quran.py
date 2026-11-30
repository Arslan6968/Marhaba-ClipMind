"""Unit tests for Quranic Respect Guard & Offline Verified Corpus Matcher."""
import pytest
from clipmind.understand.quran import (
    normalize_quranic_text,
    match_quranic_text,
    protect_quranic_boundaries,
    enforce_quranic_respect_policy,
    SURAH_CATALOG,
)
from clipmind.schemas import (
    Transcript,
    TranscriptSegment,
    EditingPlan,
    MultimodalDetectionReport,
    QuranicPresenceReport,
)


def test_surah_catalog():
    assert len(SURAH_CATALOG) == 114
    assert SURAH_CATALOG[1]["name_en"] == "Al-Fatihah"
    assert SURAH_CATALOG[112]["name_en"] == "Al-Ikhlas"
    assert SURAH_CATALOG[114]["name_en"] == "An-Nas"


def test_normalize_quranic_text():
    raw = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"
    norm = normalize_quranic_text(raw)
    assert "بسم" in norm
    assert "الله" in norm
    assert "الرحمن" in norm
    assert "الرحيم" in norm
    # Verify tashkeel is stripped
    assert "\u064e" not in norm  # fatha


def test_match_quranic_text():
    # Exact match on Surah Al-Ikhlas: 1
    match1 = match_quranic_text("قل هو الله أحد")
    assert match1 is not None
    assert match1.surah_number == 112
    assert match1.ayah_number == 1
    assert match1.surah_name_en == "Al-Ikhlas"
    assert match1.confidence >= 0.85

    # Match with Whisper-style partial transcription of Ayat-ul-Kursi
    match_kursi = match_quranic_text("الله لا إله إلا هو الحي القيوم لا تأخذه سنة ولا نوم")
    assert match_kursi is not None
    assert match_kursi.surah_number == 2
    assert match_kursi.ayah_number == 255
    assert match_kursi.surah_name_en == "Al-Baqarah"

    # Non-Quranic secular Urdu speech should not match
    assert match_quranic_text("آج ہم نئی ویڈیو بنا رہے ہیں اور یوٹیوب پر اپلوڈ کریں گے") is None


def test_protect_quranic_boundaries():
    seg1 = TranscriptSegment(id=0, start=0.0, end=4.0, text="آج ہم ایک خوبصورت تلاوت سنیں گے۔")
    seg2 = TranscriptSegment(id=1, start=4.2, end=8.5, text="بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ قُلْ هُوَ اللَّهُ أَحَدٌ")
    seg3 = TranscriptSegment(id=2, start=8.8, end=15.0, text="اللَّهُ الصَّمَدُ لَمْ يَلِدْ وَلَمْ يُولَدْ")
    t = Transcript(language="ur", segments=[seg1, seg2, seg3], full_text="...")

    # Clip starting slightly after seg2 began (e.g. at 5.0s) should snap back to include full Ayah
    s_adj, e_adj, notes = protect_quranic_boundaries(5.0, 14.0, t)
    assert s_adj <= 4.2
    assert e_adj >= 15.0
    assert len(notes) > 0


def test_enforce_quranic_respect_policy():
    plan = EditingPlan(
        plan_id="p1",
        clip_id="c1",
        template_id="gaming_highlights",  # Inappropriate template accidentally assigned
        family="gaming",
        aspect_ratio="9:16",
        layout_strategy="facecam_stacked",
        caption_spec={"pop": True, "active_color": "&H0000FFFF"},
        motion_spec={"punch_ins": True, "zoom_scale": 1.2},
        audio_spec={"allow_bgm": True, "sfx": True, "normalize_audio": False},
        graphic_spec={},
        transition_spec={"style": "whip_pan"},
        safety_overrides={},
        director_reasoning=[],
    )

    report = MultimodalDetectionReport(
        primary_category="islamic",
        primary_language="ar",
        quranic_presence=QuranicPresenceReport(
            detected=True,
            confidence=0.9,
            evidence=["بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"],
            suppress_captions=True,
            suppress_music=True,
        ),
    )

    sanitized = enforce_quranic_respect_policy(plan, report)
    # Background music and SFX must be suppressed
    assert sanitized.audio_spec["allow_bgm"] is False
    assert sanitized.audio_spec["sfx"] is False
    assert sanitized.audio_spec["normalize_audio"] is True
    # Punch-ins and whip pan must be suppressed
    assert sanitized.motion_spec["punch_ins"] is False
    assert sanitized.motion_spec["zoom_scale"] == 1.0
    assert sanitized.transition_spec["style"] == "fade"
    # Captions must be protected
    assert sanitized.safety_overrides["quran_respect"] is True
    assert sanitized.safety_overrides["suppress_captions"] is True
    assert sanitized.caption_spec["silent_on_ayat"] is True
