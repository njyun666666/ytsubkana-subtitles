"""Comprehensive unit and static security tests for ytsubkana-subtitles."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sys
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from notify_webhook import (  # noqa: E402
    build_webhook_payload,
    send_webhook,
    sign_webhook_payload,
    verify_webhook_signature,
)
from schema_validator import (  # noqa: E402
    VIDEO_ID_RE,
    compact_ruby_segment,
    is_pure_kana_or_punct,
    merge_chunked_segments,
    subtitle_filepath,
    subtitle_relpath,
    validate_and_compact_document,
    validate_video_id,
)


# ---------------------------------------------------------------------------
# 1. videoId allowlist & canonical subtitle path tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_id",
    [
        "jNQXAC9IVRw",
        "aqz-KE-bpKQ",
        "M7lc1UVf-VE",
        "dQw4w9WgXcQ",
        "-abc1234567",  # Leading hyphen (valid YouTube ID, CLI option-injection risk)
        "--123456789",  # Double leading hyphen
        "_A0-z9_B1c2",
    ],
)
def test_valid_video_ids_accepted(valid_id: str) -> None:
    assert VIDEO_ID_RE.fullmatch(valid_id)
    assert validate_video_id(valid_id) == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "abc123",  # Too short
        "abcdefghijkl",  # 12 chars (too long)
        "../etc/passwd",  # Path traversal
        "..\\..\\win",
        "abc/1234567",
        "abc 1234567",  # Whitespace
        "abc;rm -rf/",  # Shell metacharacters
        "jNQXAC9IVRw\n",  # Trailing newline bypass attempt
        "日本語12345678",  # Non-ASCII
        "ab$12345678",
    ],
)
def test_invalid_video_ids_rejected(invalid_id: str) -> None:
    with pytest.raises(ValueError):
        validate_video_id(invalid_id)
    with pytest.raises(ValueError):
        subtitle_relpath(invalid_id)


def test_subtitle_relpath_and_filepath(tmp_path: Path) -> None:
    assert subtitle_relpath("dQw4w9WgXcQ") == "subtitles/dQ/dQw4w9WgXcQ.json"
    assert subtitle_relpath("-abc1234567") == "subtitles/-a/-abc1234567.json"

    resolved = subtitle_filepath(tmp_path, "-abc1234567")
    assert resolved == (tmp_path / "subtitles" / "-a" / "-abc1234567.json").resolve()
    assert str(resolved).startswith(str((tmp_path / "subtitles").resolve()))


# ---------------------------------------------------------------------------
# 2. Schema validation & pure-kana compaction tests
# ---------------------------------------------------------------------------


def test_pure_kana_and_punctuation_compaction() -> None:
    assert is_pure_kana_or_punct("を") is True
    assert is_pure_kana_or_punct("することが") is True
    assert is_pure_kana_or_punct("コーヒー。") is True
    assert is_pure_kana_or_punct("、。！？") is True
    assert is_pure_kana_or_punct("健康") is False
    assert is_pure_kana_or_punct("日々") is False  # '々' is kanji iteration mark

    # Pure hiragana/katakana/particle must drop all optional keys even when provided
    compacted_particle = compact_ruby_segment(
        {
            "surface": "を",
            "reading": "を",
            "pos": "助詞",
            "gloss": "賓格助詞",
            "aiHighlight": True,
        }
    )
    assert compacted_particle == {"surface": "を"}

    compacted_katakana = compact_ruby_segment(
        {
            "surface": "ブレンドコーヒー",
            "reading": "ぶれんどこーひー",
            "pos": "名詞",
            "gloss": "綜合咖啡",
            "aiHighlight": True,
        }
    )
    assert compacted_katakana == {"surface": "ブレンドコーヒー"}

    # Kanji vocab retains useful fields and strips empty/None optional values
    compacted_kanji = compact_ruby_segment(
        {
            "surface": "維持",
            "reading": " いじ ",
            "pos": "名詞・サ変",
            "gloss": "維持、保持",
            "aiHighlight": True,
        }
    )
    assert compacted_kanji == {
        "surface": "維持",
        "reading": "いじ",
        "pos": "名詞・サ変",
        "gloss": "維持、保持",
        "aiHighlight": True,
    }

    compacted_kanji_empty = compact_ruby_segment(
        {
            "surface": "水",
            "reading": "みず",
            "pos": "",
            "gloss": None,
            "aiHighlight": None,
        }
    )
    assert compacted_kanji_empty == {"surface": "水", "reading": "みず"}


def test_validate_and_compact_document_sorts_rounds_and_compacts() -> None:
    raw_doc = {
        "videoId": "-abc1234567",
        "version": 1,
        "segments": [
            {
                "start": 12.456,
                "end": 16.814,
                "text": "健康を維持することが大切です。",
                "zhTW": "維持健康是非常重要的。",
                "rubySegments": [
                    {
                        "surface": "健康",
                        "reading": "けんこう",
                        "pos": "名詞",
                        "gloss": "健康",
                        "aiHighlight": False,
                    },
                    {"surface": "を", "reading": "を", "pos": "助詞"},
                    {
                        "surface": "維持",
                        "reading": "いじ",
                        "pos": "名詞・サ変",
                        "gloss": "維持、保持",
                        "aiHighlight": True,
                    },
                    {"surface": "することが", "aiHighlight": False},
                    {
                        "surface": "大切",
                        "reading": "たいせつ",
                        "pos": "形容動詞",
                        "gloss": "重要",
                        "aiHighlight": True,
                    },
                    {"surface": "です。", "pos": "助動詞"},
                ],
            },
            {
                "start": 1.234,
                "end": 4.567,
                "text": "おはようございます。",
                "zhTW": "早安。",
                "rubySegments": [{"surface": "おはようございます。", "reading": "おはようございます。"}],
            },
        ],
    }

    doc = validate_and_compact_document(raw_doc)
    assert doc["videoId"] == "-abc1234567"
    assert doc["version"] == 1
    assert len(doc["segments"]) == 2

    # Sorted ascending & rounded to 2 decimal places
    assert doc["segments"][0]["start"] == 1.23
    assert doc["segments"][0]["end"] == 4.57
    assert doc["segments"][0]["rubySegments"] == [{"surface": "おはようございます。"}]

    assert doc["segments"][1]["start"] == 12.46
    assert doc["segments"][1]["end"] == 16.81
    assert doc["segments"][1]["rubySegments"][1] == {"surface": "を"}
    assert doc["segments"][1]["rubySegments"][3] == {"surface": "することが"}
    assert doc["segments"][1]["rubySegments"][5] == {"surface": "です。"}


@pytest.mark.parametrize(
    "bad_doc",
    [
        {"videoId": "bad", "version": 1, "segments": []},
        {"videoId": "jNQXAC9IVRw", "version": 2, "segments": []},
        {
            "videoId": "jNQXAC9IVRw",
            "version": 1,
            "segments": [
                {
                    "start": -1.0,
                    "end": 2.0,
                    "text": "テスト",
                    "zhTW": "測試",
                    "rubySegments": [{"surface": "テスト"}],
                }
            ],
        },
        {
            "videoId": "jNQXAC9IVRw",
            "version": 1,
            "segments": [
                {
                    "start": 5.0,
                    "end": 5.0,
                    "text": "テスト",
                    "zhTW": "測試",
                    "rubySegments": [{"surface": "テスト"}],
                }
            ],
        },
        {
            "videoId": "jNQXAC9IVRw",
            "version": 1,
            "segments": [
                {
                    "start": 5.0,
                    "end": 4.2,
                    "text": "テスト",
                    "zhTW": "測試",
                    "rubySegments": [{"surface": "テスト"}],
                }
            ],
        },
    ],
)
def test_validate_and_compact_document_rejects_invalid(bad_doc: dict) -> None:
    with pytest.raises(ValueError):
        validate_and_compact_document(bad_doc)


# ---------------------------------------------------------------------------
# 3. Multi-chunk time-offset accumulation tests
# ---------------------------------------------------------------------------


def test_merge_chunked_segments_accumulates_offsets_and_prevents_overlaps() -> None:
    chunk_0 = [
        {"start": 0.5, "end": 4.2, "text": "第一句。", "zhTW": "第一句。", "rubySegments": [{"surface": "第一句。"}]},
        # Slightly overshoots 600.0 chunk boundary
        {"start": 596.0, "end": 600.8, "text": "邊界句。", "zhTW": "邊界句。", "rubySegments": [{"surface": "邊界句。"}]},
    ]
    chunk_1 = [
        # Relative 0.3 -> shifted 600.3, overlaps chunk_0's 600.8 end
        {"start": 0.3, "end": 3.5, "text": "第二段開頭。", "zhTW": "第二段開頭。", "rubySegments": [{"surface": "第二段開頭。"}]},
        {"start": 10.0, "end": 14.25, "text": "第二段中間。", "zhTW": "第二段中間。", "rubySegments": [{"surface": "第二段中間。"}]},
    ]
    chunk_2 = [
        {"start": 1.116, "end": 5.554, "text": "第三段。", "zhTW": "第三段。", "rubySegments": [{"surface": "第三段。"}]},
    ]

    # Intentionally pass chunks out of order to verify sorting
    merged = merge_chunked_segments([(1200.0, chunk_2), (0.0, chunk_0), (600.0, chunk_1)])

    assert len(merged) == 5
    # Chunk 0
    assert (merged[0]["start"], merged[0]["end"]) == (0.5, 4.2)
    assert (merged[1]["start"], merged[1]["end"]) == (596.0, 600.8)
    # Chunk 1 overlap clamped to 600.8
    assert (merged[2]["start"], merged[2]["end"]) == (600.8, 603.5)
    assert (merged[3]["start"], merged[3]["end"]) == (610.0, 614.25)
    # Chunk 2 shifted by +1200.0 and rounded to 2 decimals
    assert (merged[4]["start"], merged[4]["end"]) == (1201.12, 1205.55)

    # Global monotonicity and non-overlap invariant
    for idx in range(len(merged)):
        assert 0 <= merged[idx]["start"] < merged[idx]["end"]
        if idx > 0:
            assert merged[idx]["start"] >= merged[idx - 1]["end"]
            assert merged[idx]["start"] >= merged[idx - 1]["start"]

    # Caller's original chunk dicts were NOT mutated
    assert chunk_1[0]["start"] == 0.3
    assert chunk_2[0]["start"] == 1.116


def test_merge_chunked_segments_handles_nested_and_identical_starts() -> None:
    chunks = [
        (
            0.0,
            [
                {"start": 10.0, "end": 15.0, "text": "A", "zhTW": "A", "rubySegments": [{"surface": "A"}]},
                {"start": 10.0, "end": 12.0, "text": "B", "zhTW": "B", "rubySegments": [{"surface": "B"}]},
                {"start": 11.0, "end": 11.5, "text": "C", "zhTW": "C", "rubySegments": [{"surface": "C"}]},
            ],
        )
    ]
    merged = merge_chunked_segments(chunks)
    assert len(merged) == 3
    for idx, seg in enumerate(merged):
        assert 0 <= seg["start"] < seg["end"]
        if idx > 0:
            assert seg["start"] >= merged[idx - 1]["end"]


# ---------------------------------------------------------------------------
# 4. HMAC-SHA256 webhook signature generation & verification tests
# ---------------------------------------------------------------------------


def test_hmac_webhook_signature_roundtrip_and_replay_protection() -> None:
    secret = "test-webhook-secret-value-2026"
    payload = build_webhook_payload("jNQXAC9IVRw", "READY")
    assert payload == {
        "videoId": "jNQXAC9IVRw",
        "status": "READY",
        "subtitlePath": "subtitles/jN/jNQXAC9IVRw.json",
    }

    raw_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    ts = 1766100000
    signature = sign_webhook_payload(secret, raw_body, ts)

    expected_hex = hmac.new(
        secret.encode("utf-8"),
        f"{ts}.{raw_body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert signature == f"sha256={expected_hex}"

    # Valid within ±300s skew
    assert verify_webhook_signature(secret, raw_body, ts, signature, now=ts + 120) is True
    assert verify_webhook_signature(secret, raw_body, ts, signature, now=ts - 300) is True

    # Replay / clock skew > 300s rejected
    assert verify_webhook_signature(secret, raw_body, ts, signature, now=ts + 301) is False
    assert verify_webhook_signature(secret, raw_body, ts, signature, now=ts - 301) is False

    # Tampered body or wrong secret rejected
    assert verify_webhook_signature(secret, raw_body + " ", ts, signature, now=ts) is False
    assert verify_webhook_signature("wrong-secret", raw_body, ts, signature, now=ts) is False
    assert verify_webhook_signature(secret, raw_body, ts, "sha256=deadbeef", now=ts) is False


def test_webhook_failed_payload_and_send_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = build_webhook_payload("-abc1234567", "FAILED", error="Audio unavailable")
    assert payload == {
        "videoId": "-abc1234567",
        "status": "FAILED",
        "subtitlePath": "subtitles/-a/-abc1234567.json",
        "error": "Audio unavailable",
    }

    captured: dict = {}

    class DummyResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    def fake_post(
        url: str,
        *,
        data: bytes,
        headers: dict,
        timeout: float,
        allow_redirects: bool = True,
    ) -> DummyResponse:
        captured["url"] = url
        captured["data"] = data
        captured["headers"] = headers
        captured["timeout"] = timeout
        captured["allow_redirects"] = allow_redirects
        return DummyResponse()

    fake_requests = types.SimpleNamespace(post=fake_post)
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    result = send_webhook(
        callback_url="https://ytsubkana.example.com/api/webhooks/transcription",
        secret="unit-test-secret",
        video_id="-abc1234567",
        status="READY",
        timestamp=1766100100,
    )
    assert result["status_code"] == 200
    raw_body = captured["data"].decode("utf-8")
    assert verify_webhook_signature(
        "unit-test-secret",
        raw_body,
        captured["headers"]["X-YTSubKana-Timestamp"],
        captured["headers"]["X-YTSubKana-Signature"],
        now=1766100105,
    )


# ---------------------------------------------------------------------------
# 5. Sample static subtitle files integrity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "video_id",
    ["jNQXAC9IVRw", "aqz-KE-bpKQ", "M7lc1UVf-VE"],
)
def test_sample_subtitle_files_are_valid_and_compacted(video_id: str) -> None:
    path = REPO_ROOT / subtitle_relpath(video_id)
    assert path.is_file(), f"Missing sample subtitle file: {path}"

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    validated = validate_and_compact_document(raw_data)

    # Sample JSON must already be canonically sorted and compacted (no uncompacted kana)
    assert raw_data == validated
    assert len(validated["segments"]) >= 5

    # Every segment must reconstruct exact `text` from `rubySegments`
    for seg in validated["segments"]:
        reconstructed = "".join(r["surface"] for r in seg["rubySegments"])
        assert reconstructed == seg["text"]
        assert seg["zhTW"]
        for ruby in seg["rubySegments"]:
            if is_pure_kana_or_punct(ruby["surface"]):
                assert list(ruby.keys()) == ["surface"]


# ---------------------------------------------------------------------------
# 6. GitHub Actions workflow YAML static security checks
# ---------------------------------------------------------------------------


def test_subtitle_callback_workflow_static_security() -> None:
    # Ensure legacy Path B workflow and transcription script remain removed
    assert not (REPO_ROOT / ".github" / "workflows" / "transcribe.yml").exists()
    assert not (SCRIPTS_DIR / "transcribe_and_annotate.py").exists()

    wf_path = REPO_ROOT / ".github" / "workflows" / "subtitle-callback.yml"
    assert wf_path.is_file()
    content = wf_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    # 1. Push trigger on subtitles/*/*.json + manual workflow_dispatch
    assert "push:" in content
    assert 'subtitles/*/*.json' in content
    assert "workflow_dispatch:" in content

    # 2. Least-privilege permissions: contents: read only
    assert re.search(r"permissions:\s*\n\s+contents:\s*read\b", content)
    assert "actions: write" not in content
    assert "contents: write" not in content
    assert "write-all" not in content

    # 3. ZERO ${{ ... }} interpolation inside any run: block
    in_run = False
    run_indent = 0
    bad_run_lines: list[str] = []
    for idx, line in enumerate(lines, 1):
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if re.match(r"^-?\s*run\s*:", stripped):
            in_run = True
            run_indent = indent
            if "${{" in stripped:
                bad_run_lines.append(f"line {idx}: {line.strip()}")
            continue
        if in_run:
            if stripped and indent <= run_indent:
                in_run = False
            elif "${{" in line:
                bad_run_lines.append(f"line {idx}: {line.strip()}")
    assert not bad_run_lines, f"Forbidden ${{{{ ... }}}} inside run: block: {bad_run_lines}"

    # 4. Strict VIDEO_ID allowlist check in Bash + schema validator + webhook notifier
    assert "^[A-Za-z0-9_-]{11}$" in content
    assert "schema_validator" in content
    assert "scripts/notify_webhook.py" in content

    # 5. Strict repository secret isolation (zero app DB / OAuth / PAT / Gemini secrets)
    forbidden_secrets = [
        "DATABASE_URL",
        "GOOGLE_CLIENT_ID",
        "GOOGLE_CLIENT_SECRET",
        "AUTH_SECRET",
        "ADMIN_EMAILS",
        "YOUTUBE_API_KEY",
        "GEMINI_API_KEY",
        "SUBTITLES_GITHUB_TOKEN",
        "CRON_SECRET",
    ]
    for secret_name in forbidden_secrets:
        assert secret_name not in content, f"Forbidden app secret {secret_name} found in workflow"
        for py_file in SCRIPTS_DIR.glob("*.py"):
            assert secret_name not in py_file.read_text(encoding="utf-8"), (
                f"Forbidden app secret {secret_name} found in {py_file.name}"
            )

    # 6. S2 hardening: equals-sign binding for --video-id and persist-credentials: false
    assert '--video-id="${vid}"' in content
    assert "persist-credentials: false" in content


def test_leading_hyphen_video_id_cli_and_https_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --video-id=-abc1234567 parses cleanly via argparse and http:// is rejected by default."""
    import notify_webhook
    import requests

    captured: dict = {}

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    def _fake_post(url: str, *, data: bytes, headers: dict, timeout: float, allow_redirects: bool):
        captured["url"] = url
        captured["body"] = data.decode("utf-8")
        captured["headers"] = headers
        captured["allow_redirects"] = allow_redirects
        return _FakeResp()

    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setenv("WEBHOOK_SECRET", "unit-test-secret-123456")

    # Plaintext http:// rejected by default
    with pytest.raises(ValueError, match="https://"):
        notify_webhook.send_webhook(
            callback_url="http://evil.example.com/api/webhooks/transcription",
            secret="unit-test-secret-123456",
            video_id="-abc1234567",
            status="READY",
        )

    # Leading-hyphen videoId passed via equals-sign CLI flag succeeds with allow_redirects=False
    rc = notify_webhook.main(
        [
            "--video-id=-abc1234567",
            "--status=READY",
            "--callback-url=https://ytsubkana.example.com/api/webhooks/transcription",
        ]
    )
    assert rc == 0
    assert captured["allow_redirects"] is False
    assert json.loads(captured["body"])["videoId"] == "-abc1234567"

