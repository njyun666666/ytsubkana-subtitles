# AGENTS.md — `ytsubkana-subtitles` Governance & Callback CI Rules

> **Scope**: Repository-specific governance for the public `ytsubkana-subtitles` repository. All agents and contributors modifying workflows, validation scripts, or static subtitle assets MUST follow these rules in addition to the root `/home/antigravity/AGENTS.md`.

---

## 1. Strict Repository Isolation (Public Static & Push Callback Only)

* `ytsubkana-subtitles` is a **public** repository dedicated exclusively to:
  1. Hosting validated static subtitle JSON files at `subtitles/<first2>/<videoId>.json`.
  2. Running `.github/workflows/subtitle-callback.yml` on `push` to `main` (`paths: ["subtitles/*/*.json"]`) and manual `workflow_dispatch`: validates `videoId` and `version: 1` JSON Schema, then sends an HMAC-SHA256 signed `READY` webhook to `ytsubkana-app`.
* **Path B Removed**: Legacy audio transcription (`.github/workflows/transcribe.yml` and `scripts/transcribe_and_annotate.py`) has been **permanently removed**. YouTube CC downloading and furigana annotation run in the private Antigravity Cloud VM Worker (`/home/antigravity/scripts/vm_queue.py`), which commits and pushes completed JSON files here.
* **Prohibited Secrets & Coupling**:
  * MUST NEVER store, reference, or require `DATABASE_URL`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `AUTH_SECRET`, `ADMIN_EMAILS`, `YOUTUBE_API_KEY`, `GEMINI_API_KEY`, `SUBTITLES_GITHUB_TOKEN`, or `CRON_SECRET`.
  * Only **one** repository secret is permitted in GitHub Actions: `WEBHOOK_SECRET` (plus repository variable `YTSUBKANA_APP_BASE_URL`).
  * MUST NEVER mutate `ytsubkana-app` database state directly; all status updates MUST go through the HMAC-SHA256 signed webhook callback.
  * MUST NEVER commit downloaded audio/video binaries (`*.wav`, `*.mp3`, `*.m4a`, `*.opus`, `*.mp4`).

---

## 2. GitHub Actions Security Defenses

1. **Minimal Workflow Permissions**:
   * Workflows MUST declare `permissions: contents: read` ONLY and `persist-credentials: false`. Do not grant `contents: write`, `actions: write`, or broader scopes.
2. **Zero Expression Interpolation in `run:` Blocks**:
   * NEVER write `${{ inputs.* }}`, `${{ github.event.* }}`, `${{ secrets.* }}`, or any other `${{ ... }}` expression inside a `run:` block.
   * Always pass untrusted inputs and secrets through `env:` bindings and read them as quoted shell variables.
3. **Strict `videoId` & Path Validation**:
   * Re-validate every changed file matches `subtitles/<first2>/<videoId>.json` where `videoId` matches `^[A-Za-z0-9_-]{11}$` and `<first2>` equals the first 2 characters of `videoId`.
   * Pass `--video-id="${vid}"` with equals-sign binding so leading-hyphen IDs (e.g., `-abc1234567`) cannot be parsed as CLI options.

---

## 3. Unified Subtitle Schema (`version: 1`)

* **Canonical Storage Path**: `subtitles/<videoId[0:2]>/<videoId>.json`.
* **Schema & Compaction Contract**:
  * `version` MUST be `1`.
  * Every segment MUST satisfy `0 <= start < end`, rounded to 2–3 decimal places, sorted ascending.
  * Pure hiragana, katakana, particles, and punctuation `rubySegments` MUST be compacted to keep ONLY `{"surface": "..."}` (omitting `reading`, `pos`, `gloss`, `aiHighlight`).
  * Validation is enforced both on the Cloud VM Worker and inside `subtitle-callback.yml` via `scripts/schema_validator.py`.

---

## 4. HMAC-SHA256 Webhook Callback Contract

* `scripts/notify_webhook.py` sends an authenticated HTTPS-only JSON POST (`allow_redirects=False`) to `${YTSUBKANA_APP_BASE_URL}/api/webhooks/transcription`:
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
