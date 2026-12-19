"""Unified YTSubKana subtitle JSON Schema (version 1) validator & compactor.

Shared contract with ytsubkana-app:
- Strict 11-character YouTube videoId allowlist: ^[A-Za-z0-9_-]{11}$
- Storage path: subtitles/<first2>/<videoId>.json
- Timeline monotonicity: 0 <= start < end, rounded to 2 decimals, sorted ascending
- Compaction: pure hiragana/katakana/particles/punctuation rubySegments keep ONLY `surface`
- Multi-chunk time-offset accumulation preventing overlapping/backward boundaries
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# Matches characters that contain NO Kanji / alphanumeric lexical stem:
# - Hiragana: \u3040-\u309F
# - Katakana (full-width & half-width) & prolonged sound mark: \u30A0-\u30FF, \uFF65-\uFF9F
# - CJK punctuation & whitespace EXCLUDING kanji iteration mark '々' (\u3005):
#   \u3000-\u3004, \u3006-\u303F
# - Full-width punctuation/symbols: \uFF01-\uFF0F, \uFF1A-\uFF20, \uFF3B-\uFF40, \uFF5B-\uFF64
# - ASCII punctuation & whitespace
_PURE_KANA_OR_PUNCT_RE = re.compile(
    r"^[\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F"
    r"\u3000-\u3004\u3006-\u303F"
    r"\uFF01-\uFF0F\uFF1A-\uFF20\uFF3B-\uFF40\uFF5B-\uFF64"
    r"\s\.,!?;:'\"\(\)\[\]\{\}\-—―‐…・〜~]+$"
)


def validate_video_id(video_id: str) -> str:
    """Validate that video_id strictly matches the 11-char YouTube ID allowlist."""
    if not isinstance(video_id, str) or "\n" in video_id or "\r" in video_id:
        raise ValueError(f"Invalid YouTube videoId: {video_id!r}")
    if not VIDEO_ID_RE.fullmatch(video_id):
        raise ValueError(
            f"Invalid YouTube videoId {video_id!r}: must match ^[A-Za-z0-9_-]{{11}}$"
        )
    return video_id


def subtitle_relpath(video_id: str) -> str:
    """Return canonical relative path `subtitles/<first2>/<videoId>.json`."""
    vid = validate_video_id(video_id)
    return f"subtitles/{vid[:2]}/{vid}.json"


def subtitle_filepath(repo_root: Path | str, video_id: str) -> Path:
    """Resolve and verify the subtitle output path remains inside `<repo_root>/subtitles`."""
    root = Path(repo_root).resolve()
    subtitles_dir = (root / "subtitles").resolve()
    target = (root / subtitle_relpath(video_id)).resolve()
    try:
        target.relative_to(subtitles_dir)
    except ValueError as exc:
        raise ValueError(f"Resolved subtitle path escapes subtitles directory: {target}") from exc
    return target


def is_pure_kana_or_punct(surface: str) -> bool:
    """Return True if `surface` consists solely of hiragana, katakana, particles, or punctuation."""
    if not isinstance(surface, str) or not surface:
        return False
    return bool(_PURE_KANA_OR_PUNCT_RE.fullmatch(surface))


def compact_ruby_segment(segment: dict[str, Any] | BaseModel) -> dict[str, Any]:
    """Compact a single rubySegment according to YTSubKana version 1 rules.

    Pure hiragana, katakana, particle, and punctuation segments keep ONLY `surface`.
    Other segments omit empty/None optional fields (`reading`, `pos`, `gloss`, `aiHighlight`).
    """
    raw = segment.model_dump() if isinstance(segment, BaseModel) else dict(segment)
    surface = raw.get("surface")
    if not isinstance(surface, str) or surface == "":
        raise ValueError("rubySegment.surface must be a non-empty string")

    if is_pure_kana_or_punct(surface):
        return {"surface": surface}

    compacted: dict[str, Any] = {"surface": surface}

    reading = raw.get("reading")
    if isinstance(reading, str):
        reading = reading.strip()
        if reading and reading != surface:
            compacted["reading"] = reading

    pos = raw.get("pos")
    if isinstance(pos, str):
        pos = pos.strip()
        if pos:
            compacted["pos"] = pos

    gloss = raw.get("gloss")
    if isinstance(gloss, str):
        gloss = gloss.strip()
        if gloss:
            compacted["gloss"] = gloss

    ai_highlight = raw.get("aiHighlight")
    if isinstance(ai_highlight, bool):
        compacted["aiHighlight"] = ai_highlight

    return compacted


class RubySegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    surface: str = Field(..., min_length=1)
    reading: str | None = None
    pos: str | None = None
    gloss: str | None = None
    aiHighlight: bool | None = None


class SubtitleSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float
    end: float
    text: str = Field(..., min_length=1)
    zhTW: str
    rubySegments: list[RubySegment] = Field(..., min_length=1)

    @field_validator("start", "end", mode="before")
    @classmethod
    def _round_time(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Timestamp must be a number")
        return round(float(value), 2)

    @field_validator("text", "zhTW", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Text field must be a string")
        return value.strip()

    @model_validator(mode="after")
    def _check_bounds(self) -> SubtitleSegment:
        if self.start < 0:
            raise ValueError(f"Segment start must be >= 0, got {self.start}")
        if self.end <= self.start:
            raise ValueError(
                f"Segment end ({self.end}) must be strictly greater than start ({self.start})"
            )
        if not self.text:
            raise ValueError("Segment text must be non-empty")
        return self


class SubtitleDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    videoId: str
    version: Literal[1] = 1
    segments: list[SubtitleSegment]

    @field_validator("videoId")
    @classmethod
    def _check_video_id(cls, value: str) -> str:
        return validate_video_id(value)


def validate_and_compact_document(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a raw SubtitleDocument dict, sort segments ascending, and compact rubySegments."""
    if not isinstance(data, dict):
        raise ValueError("Subtitle document must be a JSON object")

    video_id = validate_video_id(data.get("videoId", ""))
    version = data.get("version")
    if version != 1 or isinstance(version, bool):
        raise ValueError(f"Unsupported subtitle schema version: {version!r} (expected 1)")

    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("segments must be a list")

    cleaned_segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            raise ValueError("Each segment must be a JSON object")
        raw_ruby = seg.get("rubySegments")
        if not isinstance(raw_ruby, list) or len(raw_ruby) == 0:
            raise ValueError("Segment rubySegments must be a non-empty list")

        compacted_ruby = [compact_ruby_segment(item) for item in raw_ruby]
        validated_seg = SubtitleSegment(
            start=seg.get("start"),
            end=seg.get("end"),
            text=seg.get("text"),
            zhTW=seg.get("zhTW", ""),
            rubySegments=[RubySegment(**r) for r in compacted_ruby],
        )
        cleaned_segments.append(
            {
                "start": validated_seg.start,
                "end": validated_seg.end,
                "text": validated_seg.text,
                "zhTW": validated_seg.zhTW,
                "rubySegments": compacted_ruby,
            }
        )

    cleaned_segments.sort(key=lambda item: (item["start"], item["end"]))

    # Final full Pydantic document check
    SubtitleDocument(
        videoId=video_id,
        version=1,
        segments=[SubtitleSegment(**seg) for seg in cleaned_segments],
    )

    return {
        "videoId": video_id,
        "version": 1,
        "segments": cleaned_segments,
    }


def merge_chunked_segments(chunks: list[tuple[float, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """Accumulate `chunk_offset_sec` onto chunked segments and prevent boundary overlaps.

    Each entry in `chunks` is `(chunk_offset_sec, segments)` where segment `start`/`end`
    are relative to that chunk's start. Returns a new list of shifted, rounded, ascending,
    non-overlapping segments with `0 <= start < end`.
    """
    shifted: list[tuple[float, float, float, dict[str, Any]]] = []

    for offset_sec, segments in chunks:
        offset = float(offset_sec)
        if offset < 0:
            raise ValueError(f"chunk_offset_sec must be >= 0, got {offset_sec}")
        for seg in segments:
            orig_start = float(seg["start"])
            orig_end = float(seg["end"])
            if orig_start < 0 or orig_end <= orig_start:
                raise ValueError(
                    f"Invalid chunk segment bounds: start={orig_start}, end={orig_end}"
                )
            duration = round(orig_end - orig_start, 2)
            new_start = round(orig_start + offset, 2)
            new_end = round(orig_end + offset, 2)
            seg_copy = copy.deepcopy(seg)
            seg_copy["start"] = new_start
            seg_copy["end"] = new_end
            shifted.append((new_start, new_end, max(0.05, duration), seg_copy))

    shifted.sort(key=lambda entry: (entry[0], entry[1]))

    merged: list[dict[str, Any]] = []
    for _, _, orig_duration, seg in shifted:
        if merged:
            prev = merged[-1]
            prev_start = prev["start"]
            prev_end = prev["end"]
            curr_start = seg["start"]
            curr_end = seg["end"]

            if curr_start < prev_end:
                if prev_end < curr_end:
                    # Partial boundary overlap: advance current start to previous end
                    curr_start = prev_end
                elif curr_start > prev_start:
                    # Nested overlap with strictly later start: trim previous end to current start
                    prev["end"] = curr_start
                else:
                    # Identical start boundary: shift current segment directly after previous
                    curr_start = prev_end
                    curr_end = round(curr_start + orig_duration, 2)

            curr_start = round(curr_start, 2)
            curr_end = round(curr_end, 2)
            if curr_end <= curr_start:
                curr_end = round(curr_start + max(0.05, orig_duration), 2)

            seg["start"] = curr_start
            seg["end"] = curr_end

        merged.append(seg)

    return merged
