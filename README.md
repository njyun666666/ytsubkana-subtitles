# ytsubkana-subtitles

Public static subtitle storage and push-triggered webhook callback repository for **YTSubKana**.

## Responsibility Boundary

This repository stores validated Japanese-learning subtitle JSON files (`version: 1` unified schema) pushed by the private Antigravity Cloud VM Worker (`/home/antigravity/scripts/vm_queue.py`) and notifies `ytsubkana-app` via HMAC-SHA256 webhook when new subtitles land on `main`.

> **Note**: Legacy Path B audio transcription (`.github/workflows/transcribe.yml` & `scripts/transcribe_and_annotate.py`) has been **removed**. Datacenter IPs cannot reliably download raw `googlevideo.com` audio without cookies, whereas the Cloud VM Worker downloads manual and auto-generated Japanese CC cleanly and produces annotated JSON with zero external Gemini API cost.

- **Static Subtitle Storage**: `subtitles/<first2>/<videoId>.json`
- **Push Callback CI**: `.github/workflows/subtitle-callback.yml`
  - Triggered automatically on `push` to `main` touching `subtitles/*/*.json` (or manually via `workflow_dispatch`).
  - Validates `videoId` (`^[A-Za-z0-9_-]{11}$`), path prefix, and `version: 1` JSON Schema via `scripts/schema_validator.py`.
  - Sends an HMAC-SHA256 signed `READY` webhook to `${YTSUBKANA_APP_BASE_URL}/api/webhooks/transcription` via `scripts/notify_webhook.py`.
  - Minimal permission: `permissions: contents: read` with `persist-credentials: false`.

## Repository Layout

```text
ytsubkana-subtitles/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .github/
│   └── workflows/
│       └── subtitle-callback.yml
├── scripts/
│   ├── schema_validator.py
│   └── notify_webhook.py
├── subtitles/
│   └── <first2>/<videoId>.json
└── tests/
    └── test_pipeline.py
```

## Required GitHub Actions Configuration

Configure only one repository secret and one repository variable (never store DB, OAuth, YouTube, or Gemini keys here):

| Type | Name | Purpose |
| :--- | :--- | :--- |
| Secret | `WEBHOOK_SECRET` | Signs `X-YTSubKana-Signature` (HMAC-SHA256) for callbacks to `ytsubkana-app`. |
| Variable | `YTSUBKANA_APP_BASE_URL` | Base HTTPS URL of the app (e.g., `https://ytsubkana-app.vercel.app`). |

## Testing

```bash
python3 -m pip install -r requirements.txt
pytest tests
```
