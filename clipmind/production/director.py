"""Autonomous Editing Director for Marhaba ClipMind.
Evaluates content category, user objective, language, speakers, visual composition,
and audio dynamics to formulate a structured EditingPlan before rendering.
Operates on the principle: Understand First -> Decide Second -> Edit Third -> Verify Last.
"""
from typing import Dict, Any, List, Optional
import uuid

from ..schemas import (
    ClipCandidate,
    UserIntent,
    MultimodalDetectionReport,
    EditingPlan,
    SourceInfo,
)
from .templates import get_template, TEMPLATE_LIBRARY
from ..understand.quran import enforce_quranic_respect_policy


class AutonomousEditingDirector:
    """The central creative decision engine that dictates editing behavior."""

    def __init__(self, settings: Optional[Any] = None):
        self.settings = settings

    def create_editing_plan(
        self,
        candidate: ClipCandidate,
        detection_report: MultimodalDetectionReport,
        intent: UserIntent,
        source_info: Optional[SourceInfo] = None,
    ) -> EditingPlan:
        """Formulates a comprehensive, verified EditingPlan tailored to the content and user objective."""
        reasoning: List[str] = []
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"

        # 1. Determine Target Template
        # Priority: explicit user preset > category + intent matching
        target_template_id = self._select_template(candidate, detection_report, intent, reasoning)
        template = get_template(target_template_id)
        family = template.get("family", "influencing")

        # 2. Layout & Aspect Ratio Strategy
        aspect_ratio = intent.aspect_ratio if intent.aspect_ratio in ("9:16", "16:9", "1:1") else "9:16"
        layout_strategy = self._determine_layout(template, detection_report, intent, source_info, reasoning)

        # 3. Typography & Caption Configuration
        caption_spec = self._configure_captions(template, detection_report, intent, reasoning)

        # 4. Motion & Pacing Dynamics
        motion_spec = self._configure_motion(template, detection_report, intent, reasoning)

        # 5. Audio Policy
        audio_spec = {
            "normalize_audio": intent.normalize_audio,
            "target_lufs": -14.0,
            "sfx": intent.sfx and family not in ("islamic", "documentary", "movie_shot"),
            "allow_bgm": family not in ("islamic", "quran_recitation"),
        }

        # 6. Graphic Elements
        graphic_spec = {
            "hook_card": template.get("hook_card", False),
            "hook_card_frame": template.get("hook_card_frame", False),
            "topic_tag": intent.topic or (detection_report.content_intents[0] if detection_report.content_intents else None),
            "speaker_pill": intent.speaker or (source_info.channel_name if source_info else None),
        }

        # 7. Transition Policy
        transition_style = "fade" if template.get("fade", False) or family in ("islamic", "cinematic", "documentary") else "cut"
        transition_spec = {
            "style": transition_style,
            "fade_duration": 0.4 if transition_style == "fade" else 0.0,
        }

        # 8. Assemble Base Plan
        plan = EditingPlan(
            plan_id=plan_id,
            clip_id=candidate.id,
            template_id=template["id"],
            family=family,
            aspect_ratio=aspect_ratio,
            layout_strategy=layout_strategy,
            caption_spec=caption_spec,
            motion_spec=motion_spec,
            audio_spec=audio_spec,
            graphic_spec=graphic_spec,
            transition_spec=transition_spec,
            safety_overrides=template.get("safety_overrides", {}).copy(),
            director_reasoning=reasoning,
        )

        # 9. Enforce Quranic & Islamic Respect Guard
        plan = enforce_quranic_respect_policy(plan, detection_report)

        return plan

    def _select_template(
        self,
        candidate: ClipCandidate,
        report: MultimodalDetectionReport,
        intent: UserIntent,
        reasoning: List[str],
    ) -> str:
        """Selects template with careful respect to user intent and content characteristics."""
        # A. Explicit User Preset
        if intent.preset and intent.preset.strip():
            user_p = intent.preset.strip().lower()
            reasoning.append(f"User requested explicit styling preset '{user_p}'.")
            return user_p

        # B. Quranic Recitation Override
        if report.quranic_presence.detected and report.quranic_presence.confidence >= 0.70:
            reasoning.append("High-confidence Quranic recitation detected; selected noble 'quran_recitation' template.")
            return "quran_recitation"

        # C. Primary Category Mapping
        cat = report.primary_category
        intents = report.content_intents

        if cat == "islamic":
            if "storytelling" in intents:
                template_id = "islamic_storytelling"
            elif "educational" in intents:
                template_id = "islamic_educational"
            else:
                template_id = "islamic_lecture"
        elif cat == "gaming":
            if report.speaker_tracking.facecam_present:
                template_id = "gaming_reactions" if "entertainment" in intents else "gaming_highlights"
            elif "competitive" in intents:
                template_id = "gaming_competitive"
            else:
                template_id = "gaming_highlights"
        elif cat == "movie_shot":
            if "dramatic" in intents:
                template_id = "dramatic_scene"
            elif "emotional" in intents:
                template_id = "emotional_scene"
            else:
                template_id = "cinematic_story"
        elif cat in ("podcast", "interview"):
            if report.speaker_tracking.speaker_count >= 2:
                template_id = "podcast_split" if report.visual_pacing == "slow" else "dynamic_switcher"
            else:
                template_id = "deep_discussion"
        elif cat in ("lecture_education", "tutorial", "business"):
            if "tutorial" in cat or "educational" in intents:
                template_id = "step_by_step" if "step" in candidate.transcript_text.lower() else "concept_deep_dive"
            else:
                template_id = "concept_deep_dive"
        elif cat in ("motivational", "speech_presentation"):
            template_id = "cinematic_motivation" if "emotional" in intents else "keynote_speaker"
        elif cat == "news_discussion":
            template_id = "breaking_news" if "news" in intents else "analyst_breakdown"
        elif cat == "influencing":
            template_id = "viral_talking_head" if candidate.dimensions.hook_strength >= 7.0 else "modern_influencer"
        else:
            # Default general entertainment / viral short
            template_id = "modern_influencer" if candidate.dimensions.hook_strength >= 6.5 else "lifestyle_creator"

        reasoning.append(
            f"Director selected template '{template_id}' based on category '{cat}' and primary intent '{intents[0] if intents else 'general'}'."
        )
        return template_id

    def _determine_layout(
        self,
        template: Dict[str, Any],
        report: MultimodalDetectionReport,
        intent: UserIntent,
        source_info: Optional[SourceInfo],
        reasoning: List[str],
    ) -> str:
        """Chooses the most visually appropriate layout strategy."""
        pref = template.get("preferred_layout", "subject_crop")

        # Gaming with facecam -> facecam_stacked
        if report.speaker_tracking.facecam_present:
            reasoning.append("Facecam detected on screen; framing with 'facecam_stacked' layout.")
            return "facecam_stacked"

        # Multi-speaker podcast with slow cuts -> split_screen
        if pref == "split_screen" and report.speaker_tracking.speaker_count >= 2:
            reasoning.append("Multi-speaker dialogue detected; utilizing 'split_screen' layout.")
            return "split_screen"

        # Widescreen cinematic scene or UI slide -> fit_blur or hook_card_5_4
        if pref in ("fit_blur", "hook_card_5_4"):
            reasoning.append(f"Content requires wide visibility; preserving composition with '{pref}'.")
            return pref

        reasoning.append(f"Standard centered subject crop adopted ('{pref}').")
        return pref

    def _configure_captions(
        self,
        template: Dict[str, Any],
        report: MultimodalDetectionReport,
        intent: UserIntent,
        reasoning: List[str],
    ) -> Dict[str, Any]:
        """Configures typography, colors, and timing behavior for subtitles."""
        base_cap = template.get("captions", {}).copy()
        lang = report.primary_language

        # Select optimal font family for language
        if lang in ("ur", "pa"):
            font = "Gulzar" if template.get("family") == "islamic" else "Nastaliq"
            base_cap["rtl"] = True
            base_cap["font"] = font
            reasoning.append(f"Urdu language detected; applying native '{font}' font with BiDi RTL alignment.")
        elif lang == "ar":
            base_cap["rtl"] = True
            base_cap["font"] = "Gulzar"
            reasoning.append("Arabic language detected; applying 'Gulzar' script.")
        else:
            font = template.get("font_family", "Poppins" if base_cap.get("pop") else "Inter")
            base_cap["rtl"] = False
            base_cap["font"] = font

        # Respect user's explicit caption language preference
        if intent.caption_lang == "none":
            base_cap["silent"] = True
            reasoning.append("User requested no captions; disabled subtitle overlay.")
        elif intent.caption_lang == "roman_urdu":
            base_cap["transliterate_roman"] = True
            reasoning.append("User requested Roman Urdu subtitles; transliterating Urdu speech.")

        return base_cap

    def _configure_motion(
        self,
        template: Dict[str, Any],
        report: MultimodalDetectionReport,
        intent: UserIntent,
        reasoning: List[str],
    ) -> Dict[str, Any]:
        """Configures camera zoom dynamics and punch-ins with restraint."""
        allow_punch_ins = template.get("punch_ins", False)
        family = template.get("family", "general")

        # Hard restraint: Never punch-in on solemn, religious, or documentary content
        if family in ("islamic", "documentary", "movie_shot"):
            allow_punch_ins = False
            reasoning.append("Director enforced motion restraint: punch-in zooms suppressed for dignified pacing.")
        elif allow_punch_ins:
            reasoning.append("Enabled loudness-triggered punch-in zooms on high-energy speech moments.")

        return {
            "punch_ins": allow_punch_ins,
            "zoom_scale": 1.15 if allow_punch_ins else 1.0,
            "fade": template.get("fade", False),
        }
