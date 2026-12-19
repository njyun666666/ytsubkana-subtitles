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
from transcribe_and_annotate import (  # noqa: E402
    ANNOTATE_MODEL,
    TRANSCRIBE_MODEL,
    extract_word_annotations,
    group_words_into_segments,
    parse_google_duration,
    split_wav_into_chunks,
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
# 4. Transcription pipeline helpers & Gemini model policy tests
# ---------------------------------------------------------------------------


def test_gemini_model_constants_are_current_generation() -> None:
    assert TRANSCRIBE_MODEL == "gemini-transcribe-1"
    assert ANNOTATE_MODEL == "gemini-4-hydrogen"

    script_text = (SCRIPTS_DIR / "transcribe_and_annotate.py").read_text(encoding="utf-8")
    assert "google-generativeai" not in script_text
    assert "google.generativeai" not in script_text
    assert not re.search(r"gemini-(1\.5|2\.0|2\.5)-", script_text)


def test_parse_duration_and_word_grouping() -> None:
    assert parse_google_duration("0.100s") == pytest.approx(0.1)
    assert parse_google_duration("12.345s") == pytest.approx(12.345)
    assert parse_google_duration("0s") == pytest.approx(0.0)
    assert parse_google_duration(None) is None

    fake_response = types.SimpleNamespace(
        steps=[
            types.SimpleNamespace(
                content=[
                    types.SimpleNamespace(
                        annotations=[
                            types.SimpleNamespace(
                                type="word_info",
                                text="健康",
                                start_offset="0.200s",
                                end_offset="0.700s",
                            ),
                            types.SimpleNamespace(
                                type="word_info",
                                text="です。",
                                start_offset="0.720s",
                                end_offset="1.200s",
                            ),
                            types.SimpleNamespace(
                                type="word_info",
                                text="毎日",
                                start_offset="2.500s",
                                end_offset="3.000s",
                            ),
                            types.SimpleNamespace(
                                type="word_info",
                                text="歩きます。",
                                start_offset="3.050s",
                                end_offset="3.800s",
                            ),
                        ]
                    )
                ]
            )
        ]
    )
    words = extract_word_annotations(fake_response)
    assert len(words) == 4
    segments = group_words_into_segments(words)
    assert segments == [
        {"start": 0.2, "end": 1.2, "text": "健康です。"},
        {"start": 2.5, "end": 3.8, "text": "毎日歩きます。"},
    ]


def test_split_wav_into_chunks(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample_16k_mono.wav"
    sample_rate = 16000
    duration_sec = 5
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * (sample_rate * duration_sec))

    # Shorter than chunk_duration_sec -> single chunk without copy
    single = split_wav_into_chunks(wav_path, chunk_duration_sec=10.0)
    assert single == [(0.0, wav_path)]

    # Split 5s WAV into 2s chunks -> offsets 0.0, 2.0, 4.0
    out_dir = tmp_path / "chunks"
    chunks = split_wav_into_chunks(wav_path, chunk_duration_sec=2.0, out_dir=out_dir)
    assert [offset for offset, _ in chunks] == [0.0, 2.0, 4.0]
    for _, path in chunks:
        assert path.is_file()


def test_run_pipeline_end_to_end_with_mocked_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transcribe_and_annotate as ta

    # Create a 4-second 16kHz mono WAV so chunk_duration_sec=2.0 yields 2 chunks (offsets 0.0 and 2.0)
    wav_path = tmp_path / "audio_16k_mono.wav"
    sample_rate = 16000
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * (sample_rate * 4))

    transcribe_calls: list[dict] = []
    annotate_calls: list[dict] = []

    class FakeTranscribeClient:
        def __init__(self) -> None:
            self.files = MagicMock()
            self.files.upload.return_value = types.SimpleNamespace(
                uri="https://generativelanguage.googleapis.com/v1beta/files/mock-audio",
                mime_type="audio/wav",
                name="files/mock-audio",
            )
            self.interactions = MagicMock()
            self.interactions.create.side_effect = self._create

        def _create(self, **kwargs):
            transcribe_calls.append(kwargs)
            return types.SimpleNamespace(
                output_text="健康を維持します。",
                steps=[
                    types.SimpleNamespace(
                        content=[
                            types.SimpleNamespace(
                                annotations=[
                                    types.SimpleNamespace(
                                        type="word_info",
                                        text="健康を維持します。",
                                        start_offset="0.200s",
                                        end_offset="1.800s",
                                    )
                                ]
                            )
                        ]
                    )
                ],
            )

    class FakeAnnotateClient:
        def __init__(self) -> None:
            self.interactions = MagicMock()
            self.interactions.create.side_effect = self._create

        def _create(self, **kwargs):
            annotate_calls.append(kwargs)
            return types.SimpleNamespace(
                output_text=json.dumps(
                    {
                        "segments": [
                            {
                                "index": 0,
                                "text": "健康を維持します。",
                                "zhTW": "維持健康。",
                                "rubySegments": [
                                    {
                                        "surface": "健康",
                                        "reading": "けんこう",
                                        "pos": "名詞",
                                        "gloss": "健康",
                                        "aiHighlight": False,
                                    },
                                    {"surface": "を", "pos": "助詞"},
                                    {
                                        "surface": "維持",
                                        "reading": "いじ",
                                        "pos": "名詞・サ変",
                                        "gloss": "維持",
                                        "aiHighlight": True,
                                    },
                                    {"surface": "します。", "reading": "します。"},
                                ],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            )

    def fake_factory(*, api_version: str | None = None):
        return FakeTranscribeClient() if api_version == "v1beta" else FakeAnnotateClient()

    monkeypatch.setattr(ta, "_create_genai_client", fake_factory)

    out_path = ta.run_pipeline(
        video_id="-abc1234567",
        audio_path=wav_path,
        repo_root=tmp_path,
        chunk_duration_sec=2.0,
    )
    assert out_path == (tmp_path / "subtitles" / "-a" / "-abc1234567.json").resolve()
    assert out_path.is_file()
    assert len(transcribe_calls) == 2
    assert all(c["model"] == "gemini-transcribe-1" for c in transcribe_calls)
    assert len(annotate_calls) == 2
    assert all(c["model"] == "gemini-4-hydrogen" for c in annotate_calls)

    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["videoId"] == "-abc1234567"
    assert written["version"] == 1
    assert len(written["segments"]) == 2
    # Chunk 0: 0.2..1.8; Chunk 1 (+2.0 offset): 2.2..3.8
    assert (written["segments"][0]["start"], written["segments"][0]["end"]) == (0.2, 1.8)
    assert (written["segments"][1]["start"], written["segments"][1]["end"]) == (2.2, 3.8)
    # Pure kana/particles compacted to surface only
    assert written["segments"][0]["rubySegments"][1] == {"surface": "を"}
    assert written["segments"][0]["rubySegments"][3] == {"surface": "します。"}


# ---------------------------------------------------------------------------
# 5. HMAC-SHA256 webhook signature generation & verification tests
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
# 6. Sample static subtitle files integrity tests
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
# 7. GitHub Actions workflow YAML static security checks
# ---------------------------------------------------------------------------


def test_transcribe_workflow_static_security() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "transcribe.yml"
    assert wf_path.is_file()
    content = wf_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    # 1. Dual triggers: repository_dispatch (transcribe-video) + workflow_dispatch
    assert "repository_dispatch:" in content
    assert "transcribe-video" in content
    assert "workflow_dispatch:" in content

    # 2. Least-privilege permissions: contents: write only
    assert re.search(r"permissions:\s*\n\s+contents:\s*write\b", content)
    assert "actions: write" not in content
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

    # 4. Strict VIDEO_ID allowlist check in Bash
    assert "^[A-Za-z0-9_-]{11}$" in content

    # 5. CLI option injection guard: yt-dlp with -- and full YouTube URL
    assert '-- "https://www.youtube.com/watch?v=${VIDEO_ID}"' in content

    # 6. ffmpeg 16kHz mono PCM conversion
    assert "-ar 16000 -ac 1" in content

    # 7. Always notifies webhook on success or failure
    assert "if: always()" in content
    assert "scripts/notify_webhook.py" in content

    # 8. Strict repository secret isolation (zero app DB / OAuth / PAT secrets)
    forbidden_secrets = [
        "DATABASE_URL",
        "GOOGLE_CLIENT_ID",
        "GOOGLE_CLIENT_SECRET",
        "AUTH_SECRET",
        "ADMIN_EMAILS",
        "YOUTUBE_API_KEY",
        "SUBTITLES_GITHUB_TOKEN",
        "CRON_SECRET",
    ]
    for secret_name in forbidden_secrets:
        assert secret_name not in content, f"Forbidden app secret {secret_name} found in workflow"
        for py_file in SCRIPTS_DIR.glob("*.py"):
            assert secret_name not in py_file.read_text(encoding="utf-8"), (
                f"Forbidden app secret {secret_name} found in {py_file.name}"
            )

    # 9. S2 hardening: equals-sign binding for --video-id and persist-credentials: false
    assert '--video-id="${VIDEO_ID}"' in content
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

