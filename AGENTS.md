# AGENTS.md — `ytsubkana-subtitles` Governance & Media CI Rules

> **Scope**: Repository-specific governance for the public `ytsubkana-subtitles` repository. All agents and contributors modifying workflows, transcription scripts, or static subtitle assets MUST follow these rules in addition to the root `/home/antigravity/AGENTS.md`.

---

## 1. Strict Repository Isolation (Public Static & Media CI Only)

* `ytsubkana-subtitles` is a **public** repository dedicated exclusively to:
  1. Hosting validated static subtitle JSON files at `subtitles/<first2>/<videoId>.json`.
  2. Running the Path B GitHub Actions audio transcription workflow (`yt-dlp` + `ffmpeg` 16kHz/mono + Gemini transcription/annotation + commit/push + HMAC webhook callback).
* **Prohibited Secrets & Coupling**:
  * MUST NEVER store, reference, or require application database or OAuth secrets (`DATABASE_URL`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `AUTH_SECRET`, `ADMIN_EMAILS`, `YOUTUBE_API_KEY`, `SUBTITLES_GITHUB_TOKEN`, `CRON_SECRET`).
  * Only two repository secrets are permitted in GitHub Actions: `GEMINI_API_KEY` and `WEBHOOK_SECRET`.
  * MUST NEVER mutate `ytsubkana-app` database state directly; all status updates (`READY` / `FAILED`) MUST go through the HMAC-SHA256 signed webhook callback.
  * MUST NEVER commit downloaded audio/video binaries (`*.wav`, `*.mp3`, `*.m4a`, `*.opus`, `*.mp4`).

---

## 2. GitHub Actions & CLI Injection Defenses

1. **Minimal Workflow Permissions**:
   * Workflows MUST declare `permissions: contents: write` ONLY. Do not grant `actions: write`, `packages: write`, or broader scopes.
2. **Dual Dispatch Triggers**:
   * `.github/workflows/transcribe.yml` MUST support both `repository_dispatch` (`types: [transcribe-video]`, compatible with least-privilege `Contents: Write` PAT) and manual `workflow_dispatch`.
3. **Zero Expression Interpolation in `run:` Blocks**:
   * NEVER write `${{ inputs.* }}`, `${{ github.event.* }}`, `${{ secrets.* }}`, or any other `${{ ... }}` expression inside a `run:` block.
   * Always pass untrusted inputs and secrets through `env:` bindings and read them as quoted shell variables (`"${VIDEO_ID}"`).
4. **Strict `videoId` Allowlist**:
   * Re-validate `VIDEO_ID` against `^[A-Za-z0-9_-]{11}$` in Bash before executing any media download, path calculation, git command, or webhook call, and re-validate inside every Python script.
5. **Leading-Hyphen CLI Option Injection Guard**:
   * Valid YouTube IDs may begin with `-` (e.g., `-abc1234567`).
   * All `yt-dlp` invocations MUST terminate option parsing with `--` and pass the full YouTube watch URL:
     ```bash
     yt-dlp -f "bestaudio/best" --no-playlist --extract-audio --audio-format wav -o "$WORK_DIR/raw.%(ext)s" -- "https://www.youtube.com/watch?v=${VIDEO_ID}"
     ```
   * Audio normalization MUST produce 16kHz mono PCM WAV (`ffmpeg -y -i "$RAW_FILE" -ar 16000 -ac 1 -c:a pcm_s16le "$WORK_DIR/audio_16k_mono.wav"`).

---

## 3. Gemini API & Unified Subtitle Schema (`version: 1`)

* **SDK & Models**:
  * Use the official `google-genai >= 3.8.0` SDK (`from google import genai`) via the Interactions API.
  * Speech-to-text: `gemini-transcribe-1` (`api_version="v1beta"`, `verbatim` mode with `timestamp_granularities: ["word"]`).
  * Annotation (`zhTW` + `rubySegments`): `gemini-4-hydrogen` with structured JSON `response_format`.
  * NEVER use legacy/deprecated models (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`) or the deprecated `google-generativeai` package.
* **Canonical Storage Path**: `subtitles/<videoId[0:2]>/<videoId>.json`.
* **Schema & Compaction Contract**:
  * `version` MUST be `1`.
  * Every segment MUST satisfy `0 <= start < end`, rounded to 2 decimal places, sorted ascending.
  * Multi-chunk transcription MUST accumulate `chunk_offset_sec` and clamp chunk boundaries to prevent overlapping or backward timestamps.
  * Pure hiragana, katakana, particles, and punctuation `rubySegments` MUST be compacted to keep ONLY `{"surface": "..."}` (omitting `reading`, `pos`, `gloss`, `aiHighlight`).

---

## 4. HMAC-SHA256 Webhook Callback Contract

* On both success and failure (`if: always()`), `scripts/notify_webhook.py` sends an authenticated JSON POST to `CALLBACK_URL` (when configured):
  * Headers:
    * `X-YTSubKana-Timestamp`: Unix epoch seconds (integer string)
    * `X-YTSubKana-Signature`: `sha256=<hex>` computed as `HMAC-SHA256(WEBHOOK_SECRET, f"{timestamp}.{raw_body}")`
  * JSON body: `{"videoId": "<11-char ID>", "status": "READY" | "FAILED", "subtitlePath": "subtitles/<first2>/<videoId>.json", "error"?: "..."}`

---

## 5. Verification Before Commit

1. Run unit & static security tests:
   ```bash
   pytest tests
   ```
2. Run workspace security gate:
   ```bash
   bash /home/antigravity/.agents/skills/ytsubkana-security-gate/scripts/verify-security.sh
   ```
