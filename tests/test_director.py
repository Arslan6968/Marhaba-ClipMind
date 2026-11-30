"""Unit tests for Autonomous Editing Director & Template Library."""
import pytest
from clipmind.production.director import AutonomousEditingDirector
from clipmind.production.templates import get_template, list_templates_by_family, TEMPLATE_LIBRARY
from clipmind.schemas import (
    ClipCandidate,
    EvaluationDimensions,
    UserIntent,
    MultimodalDetectionReport,
    QuranicPresenceReport,
    SpeakerTrackingSummary,
)


def test_template_library_coverage():
    assert len(TEMPLATE_LIBRARY) >= 30
    families = {"islamic", "gaming", "influencing", "movie_shot", "podcast", "educational", "motivational", "news_discussion"}
    for fam in families:
        fam_templates = list_templates_by_family(fam)
        assert len(fam_templates) >= 5, f"Family {fam} has fewer than 5 templates!"


def test_director_islamic_quran_plan():
    director = AutonomousEditingDirector()
    cand = ClipCandidate(
        id="c_islamic_1",
        start=10.0,
        end=45.0,
        duration=35.0,
        dimensions=EvaluationDimensions(),
        title="Surah Al-Ikhlas Bayan",
        transcript_text="قُلْ هُوَ اللَّهُ أَحَدٌ اللَّهُ الصَّمَدُ یہ توحید کا اہم ترین سبق ہے۔",
    )
    report = MultimodalDetectionReport(
        primary_category="islamic",
        primary_language="ur",
        content_intents=["religious", "educational"],
        quranic_presence=QuranicPresenceReport(
            detected=True,
            confidence=0.95,
            evidence=["قُلْ هُوَ اللَّهُ أَحَدٌ"],
            suppress_captions=True,
            suppress_music=True,
        ),
    )
    intent = UserIntent(objective="best_overall")

    plan = director.create_editing_plan(cand, report, intent)
    assert plan.family == "islamic"
    # Quran respect overrides must be active
    assert plan.audio_spec["allow_bgm"] is False
    assert plan.audio_spec["sfx"] is False
    assert plan.motion_spec["punch_ins"] is False
    assert plan.safety_overrides["quran_respect"] is True
    assert plan.safety_overrides["suppress_captions"] is True
    assert len(plan.director_reasoning) > 0


def test_director_gaming_facecam_plan():
    director = AutonomousEditingDirector()
    cand = ClipCandidate(
        id="c_gaming_1",
        start=50.0,
        end=75.0,
        duration=25.0,
        dimensions=EvaluationDimensions(hook_strength=8.5),
        title="Insane 1v4 Clutch",
        transcript_text="Look at this clutch, oh my god we wiped the entire squad!",
    )
    report = MultimodalDetectionReport(
        primary_category="gaming",
        primary_language="en",
        content_intents=["entertainment"],
        speaker_tracking=SpeakerTrackingSummary(
            speaker_count=1,
            facecam_present=True,
        ),
    )
    intent = UserIntent(objective="funny")

    plan = director.create_editing_plan(cand, report, intent)
    assert plan.family == "gaming"
    assert plan.layout_strategy == "facecam_stacked"
    assert plan.motion_spec["punch_ins"] is True
    assert plan.audio_spec["allow_bgm"] is True


def test_director_cinematic_movie_plan():
    director = AutonomousEditingDirector()
    cand = ClipCandidate(
        id="c_cinema_1",
        start=100.0,
        end=140.0,
        duration=40.0,
        dimensions=EvaluationDimensions(visual_suitability=9.0),
        title="Dramatic Interrogation",
        transcript_text="Tell me where the codes are hidden before time runs out.",
    )
    report = MultimodalDetectionReport(
        primary_category="movie_shot",
        primary_language="en",
        content_intents=["dramatic"],
    )
    intent = UserIntent(objective="best_overall")

    plan = director.create_editing_plan(cand, report, intent)
    assert plan.family == "movie_shot"
    assert plan.layout_strategy == "fit_blur"
    assert plan.motion_spec["punch_ins"] is False
    assert plan.transition_spec["style"] == "fade"
