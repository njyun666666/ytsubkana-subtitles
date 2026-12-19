# ytsubkana-subtitles

Public static subtitle storage and Path B audio transcription CI repository for **YTSubKana**.

## Responsibility Boundary

This repository stores validated Japanese-learning subtitle files (`version: 1` unified JSON schema) and executes heavy audio transcription jobs inside GitHub Actions when YouTube closed captions (Path A in `ytsubkana-app`) are unavailable.

- **Static Subtitle Storage**: `subtitles/<first2>/<videoId>.json`
- **Path B Media CI**: `.github/workflows/transcribe.yml`
  - Triggered by `repository_dispatch` (`event_type: "transcribe-video"`) from `ytsubkana-app` using a least-privilege Fine-grained PAT (`Contents: Read and write`), or manually via `workflow_dispatch`.
  - Extracts 16kHz mono PCM audio using `yt-dlp` (with `--` option terminator) and `ffmpeg`.
  - Transcribes Japanese speech with `gemini-transcribe-1` (`v1beta`, `verbatim` mode with word timestamps) and annotates Traditional Chinese (`zhTW`) + compacted furigana `rubySegments` using `gemini-4-hydrogen` via `google-genai >= 3.8.0`.
  - Validates and compacts output via `scripts/schema_validator.py`, commits to `main`, and sends an HMAC-SHA256 signed status callback (`READY` or `FAILED`) via `scripts/notify_webhook.py`.

## Repository Layout

```text
ytsubkana-subtitles/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .github/
│   └── workflows/
│       └── transcribe.yml
├── scripts/
│   ├── schema_validator.py
│   ├── transcribe_and_annotate.py
│   └── notify_webhook.py
├── subtitles/
│   ├── jN/jNQXAC9IVRw.json
│   ├── aq/aqz-KE-bpKQ.json
│   └── M7/M7lc1UVf-VE.json
└── tests/
    └── test_pipeline.py
```

## Required GitHub Actions Secrets

Configure only these two repository secrets (never store app database or OAuth secrets here):

| Secret | Purpose |
| :--- | :--- |
| `GEMINI_API_KEY` | Calls `gemini-transcribe-1` and `gemini-4-hydrogen` via `google-genai`. |
| `WEBHOOK_SECRET` | Signs `X-YTSubKana-Signature` (HMAC-SHA256) for callbacks to `ytsubkana-app`. |

## Local Development & Testing

```bash
python3 -m pip install -r requirements.txt
pytest tests
```

### Manual Transcription Run (Local)

```bash
export GEMINI_API_KEY="your-key"
python3 scripts/transcribe_and_annotate.py \
  --video-id jNQXAC9IVRw \
  --audio /path/to/audio_16k_mono.wav \
  --repo-root .
```
