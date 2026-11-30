# Marhaba ClipMind

**A local-first video clipping and editing engine for Windows, macOS, and Linux.** ClipMind analyzes speech and visual signals, proposes short clips, renders them in a selected style, and produces review materials. AI inference and rendering run locally; retrieving a remote source or model may contact the relevant platform or model host.

[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Local-first processing](https://img.shields.io/badge/Processing-local--first-10B981.svg)](#privacy-and-platform-limits)

ClipMind is designed for CPU-first computers, including systems with 8 GB of RAM. Actual capacity depends on free memory, model size, media duration, codecs, and the selected output. It requires no paid cloud AI API keys.

## What it does

- **Finds candidate moments** using transcription, audio energy, scene cuts, visual sampling, and optional platform signals. Candidates are ranked with a nine-dimension heuristic and checked for context and overlap.
- **Understands common content types** across 16 categories, including gaming, podcasts, education, Islamic content, news, sports, business, and entertainment.
- **Directs each clip** with one of 48 templates in eight families or one of eight legacy CLI presets. The director can select framing, captions, motion, transitions, and audio policies based on the content and user intent.
- **Supports English and Urdu workflows**, including original-language captions, Roman Urdu captions, and bundled Urdu fonts. Caption quality depends on transcription confidence and the installed FFmpeg build; review the result.
- **Provides local review modes:** rules-based selection, optional local llama.cpp review, or a paused agent workflow with contact sheets and answer files.
- **Renders and verifies exports**, then creates a composite check image, per-clip check images, a manifest, and a posting guide when clips are produced.
- **Remakes finished clips** with a new hook, title, aspect ratio, caption mode, or preset without fetching or transcribing the source again.

Moment scores and trend signals are estimates. They do not guarantee factual accuracy, virality, or platform performance.

## Quick start

### 1. Install the system tools

Install Python 3.11 or newer, FFmpeg/FFprobe, and yt-dlp. For YouTube extraction, also install Node.js or Deno so yt-dlp can use a JavaScript runtime. For subtitle rendering, use an FFmpeg build that includes the `subtitles` filter and libass support. On Windows, one option is:

```powershell
winget install Gyan.FFmpeg
winget install OpenJS.NodeJS.LTS
```

### 2. Install Python dependencies and check readiness

```powershell
git clone https://github.com/Arslan6968/Marhaba-ClipMind.git
cd Marhaba-ClipMind
python -m pip install -r requirements.txt
python clipmind.py doctor
```

Doctor reports the tools, model locations, fonts, and available memory it finds. Resolve any `[FAIL]` relevant to your workflow before processing. Whisper weights may be fetched on demand if they are not installed locally, so first use may require network access. The optional local llama.cpp brain is not required for normal rule-based processing.

### 3. Create clips

```powershell
python clipmind.py clip "C:\Videos\interview.mp4" --intent "clear, self-contained advice about building habits" --max-clips 4 --compact
```

For a permitted, accessible public source URL:

```powershell
python clipmind.py clip "https://www.youtube.com/watch?v=VIDEO_ID" --intent "educational takeaways" --max-clips 4
```

For Urdu speech where the language is known:

```powershell
python clipmind.py clip "lecture.mp4" --language ur --caption-lang original --preset islamic
```

The default output is under `clipmind_workspace/`. Use `--out DIR` to choose another destination. Available commands and flags are listed in [CLI reference](references/cli-reference.md).

## Workflows

### Inspect a source before clipping

```powershell
python clipmind.py probe "<URL_OR_FILE>" --json
```

If the user has not provided a goal, use probe information to ask only the questions needed to choose clip focus or style.

### Discover videos

```powershell
python clipmind.py find "<CREATOR_OR_CHANNEL>" --topic "artificial intelligence" --sort hot --within week --count 6
python clipmind.py trend "<TOPIC>" --count 8
```

Discovery returns candidates and demand signals. Review and select a source before clipping it; discovery is not permission to download a whole channel.

### Explore styles

```powershell
python clipmind.py styles
```

The template library has 48 IDs in eight families: Islamic, gaming, influencing, movie/cinematic, podcast, educational, motivational, and news/commentary. CLI presets are a smaller compatibility list: `clean`, `dynamic`, `podcast`, `gaming`, `educational`, `social_media`, `islamic`, and `cinematic`. Use `styles` to view the template IDs and descriptions.

### Agent-assisted story review

```powershell
python clipmind.py clip "video.mp4" --intent "complete story with a clear payoff" --brain agent
```

If the command pauses with exit code `3`, read `STORY_TASK.md` and `STORY_TASK.json` in the reported agent directory and visually inspect the referenced JPG contact sheets. Write grounded answers to the matching `<clip_id>.story.answer.json` files, then rerun the exact original command. ClipMind also accepts a combined `STORY_ANSWERS.json`. See the schema and behavior in the [CLI reference](references/cli-reference.md).

### Remake without reprocessing

```powershell
python clipmind.py remake "clipmind_workspace/<job>/clips" --clip 1 --preset gaming --hook "This *one setting* changes everything"
```

Clip indices are one-based and `--clip` may be repeated. Remake uses the finished job files and manifest; it still requires working FFmpeg/render dependencies.

## Understand and verify the output

A job that renders clips normally contains:

| File | Purpose |
| --- | --- |
| `clip_*.mp4` | Rendered video exports |
| `check_<clip_id>.jpg` | Visual inspection strip for an individual clip |
| `check_all.jpg` | Composite review strip covering rendered clips |
| `manifest.json` | Job settings, candidate decisions, and export verification data |
| `POSTING.md` | Draft titles, captions, hashtags, and publishing notes |

Before sharing a result, inspect `check_all.jpg` and each relevant individual check image. Confirm every reported MP4 exists and its manifest verification is successful. Check framing, subtitle legibility, hook accuracy, and whether the clip preserves enough context. If a render needs a change, use `remake` and review the new images. A completed command can legitimately return zero clips when nothing passes the quality gate.

## System requirements and configuration

- **Operating systems:** Windows, macOS, or Linux with a compatible Python and FFmpeg installation.
- **Memory:** 8 GB total RAM is a target profile, not a guarantee. Close memory-heavy applications or select `--whisper-model tiny` when free memory is limited. `base` is the default; `small` can improve transcription quality at greater compute and memory cost.
- **Python:** Python 3.11 or newer with packages from `requirements.txt`.
- **Media tools:** FFmpeg and FFprobe. The subtitle filter and libass are needed for burned-in captions. A JavaScript runtime (Node.js or Deno) improves YouTube extraction support.
- **Models:** YuNet is bundled when present in `clipmind/models/`. Whisper model files may be cached under the configured model/data paths or retrieved on demand. A GGUF model can be configured for the optional local LLM brain.
- **Configuration:** See `clipmind/config.py` for supported paths and environment variables such as `CLIPMIND_WHISPER_SIZE`, `CLIPMIND_WHISPER_PATH`, `CLIPMIND_MODELS_DIR`, and `CLIPMIND_DATA_DIR`.

## Privacy and platform limits

- ClipMind does not require paid OpenAI, Gemini, Claude, or Groq APIs. Speech analysis, moment selection, and rendering are designed to run locally.
- Remote source retrieval uses the relevant platform or URL over the network. On-demand model setup may contact its model host. Do not treat network retrieval as local-only activity.
- Process only files and URLs you are authorized to use. ClipMind does not bypass DRM, login or age gates, paywalls, bot checks, or other access controls. Platform behavior, supported formats, and availability can change.
- Avoid requesting or processing entire channels automatically. `find` and `trend` are for bounded discovery; select individual sources for clipping.
- `prune` permanently deletes old items from the configured cache. Use it only when you intend to remove cached data.
- The Quranic safeguard uses a selected offline passage corpus and Arabic transcript-segment timing. It is not a complete Quran corpus, a verified recitation detector, or a guarantee that every ayah boundary is preserved. Treat ASR text and detected references as unverified scripture; inspect sacred-content outputs carefully.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Doctor reports FFmpeg or subtitle filter missing | Install or select an FFmpeg build with the `subtitles` filter/libass, then rerun `python clipmind.py doctor`. |
| YouTube extraction is unreliable | Update yt-dlp and install Node.js or Deno. Respect any platform restriction reported by the tool. |
| Low-memory or slow run | Close other applications, use `--whisper-model tiny`, and process a bounded source section with `--section START-END`. |
| No clips produced | Check the pipeline message and `rejected_candidates` in the manifest when available; the quality gate may reject all candidates. Try a clearer intent or a narrower section. |
| Urdu captions are missing or malformed | Confirm the FFmpeg subtitle filter, bundled fonts, selected language, and caption mode; inspect the check images before sharing. |
| Agent mode pauses | Exit code `3` means review files are waiting for agent answers; follow the agent review workflow above. |

## Python integration

The pipeline can be called without coupling to the CLI. `progress_cb` receives stage, percentage, and message; `CancellationToken` can request cancellation. This is an integration surface, not a deployed service configuration.

```python
from pathlib import Path

from clipmind.pipeline.runner import ClipMindPipeline
from clipmind.pipeline.state import CancellationToken
from clipmind.schemas import UserIntent

pipeline = ClipMindPipeline(work_root=Path("/data/jobs"))
result = pipeline.run(
    source_input="/data/uploads/podcast.mp4",
    user_intent=UserIntent(
        objective="educational",
        topic="startup finance",
        aspect_ratio="9:16",
        max_clips=4,
    ),
    progress_cb=lambda stage, pct, message: print(f"{stage}: {pct:.0%} {message}"),
    cancel_token=CancellationToken(),
)
```

## Development

Install dependencies, run the readiness check, then run the automated suite:

```powershell
python -m pip install -r requirements.txt
python clipmind.py doctor
python -m pytest
```

## Related projects

- [Marhaba-ClipMind](https://github.com/Arslan6968/Marhaba-ClipMind) — this project
- [Marhaba-Vox](https://github.com/Arslan6968/Marhaba-Vox) — local voice and audio tools
- [Marhaba-Project-Continuity](https://github.com/Arslan6968/Marhaba-Project-Continuity) — agent workflow continuity
