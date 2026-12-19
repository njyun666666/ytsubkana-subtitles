"""Path B audio transcription & Japanese furigana annotation pipeline.

Uses the official `google-genai >= 3.8.0` SDK via the Interactions API:
- Speech-to-text: `gemini-transcribe-1` (`v1beta`, `verbatim` mode with word timestamps)
- Translation & furigana annotation: `gemini-4-hydrogen` (structured JSON `response_format`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schema_validator import (  # noqa: E402
    merge_chunked_segments,
    subtitle_filepath,
    validate_and_compact_document,
    validate_video_id,
)

TRANSCRIBE_MODEL = (
    os.environ.get("GEMINI_TRANSCRIBE_MODEL", "").strip() or "gemini-transcribe-1"
)
ANNOTATE_MODEL = (
    os.environ.get("GEMINI_MODEL", "").strip() or "gemini-helium"
)

DEFAULT_CHUNK_DURATION_SEC = 600.0  # 10 minutes per chunk
DEFAULT_ANNOTATION_BATCH_SIZE = 25

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")
_SENTENCE_END_CHARS = ("。", "！", "？", "!", "?")

ANNOTATION_SYSTEM_INSTRUCTION = """You are a Japanese language pedagogy annotator for Traditional Chinese (Taiwan) learners.
For each input Japanese subtitle segment (identified by `index` and `text`), return:
1. `zhTW`: Natural Traditional Chinese (Taiwan) translation matching the spoken tone.
2. `rubySegments`: Exhaustive, ordered tokenization of `text` so concatenating every `surface` equals `text` exactly.
   - For words containing Kanji (or Kanji + okurigana compounds where reading helps learners):
     provide `surface`, `reading` (hiragana only), `pos` (Japanese POS tag such as 名詞, 動詞, 形容詞, 形容動詞, 名詞・サ変, 副詞),
     `gloss` (concise Traditional Chinese definition), and `aiHighlight` (true for useful N3-N1 or key topic vocabulary, false for basic everyday words).
   - For pure hiragana, katakana, particles, auxiliary endings, and punctuation:
     provide ONLY `surface` (omit `reading`, `pos`, `gloss`, `aiHighlight`).
Return strictly valid JSON matching the requested schema."""


class AnnotatedRubySegment(BaseModel):
    surface: str = Field(..., min_length=1)
    reading: str | None = None
    pos: str | None = None
    gloss: str | None = None
    aiHighlight: bool | None = None


class AnnotatedSegmentItem(BaseModel):
    index: int
    text: str
    zhTW: str
    rubySegments: list[AnnotatedRubySegment]


class AnnotatedBatchResponse(BaseModel):
    segments: list[AnnotatedSegmentItem]


def parse_google_duration(value: str | float | int | None) -> float | None:
    """Parse a Google protobuf duration string (e.g. '1.250s') into float seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        match = _DURATION_RE.match(value)
        if match:
            return float(match.group(1))
    return None


def get_wav_duration_seconds(audio_path: Path) -> float:
    """Return duration in seconds of a WAV file."""
    with wave.open(str(audio_path), "rb") as wf:
        frame_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if frame_rate <= 0:
            return 0.0
        return n_frames / float(frame_rate)


def split_wav_into_chunks(
    audio_path: Path,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    out_dir: Path | None = None,
) -> list[tuple[float, Path]]:
    """Split a 16kHz/mono PCM WAV file into sequential chunks with exact start offsets.

    Returns a list of `(chunk_offset_sec, chunk_path)` tuples.
    If the input is shorter than or equal to `chunk_duration_sec`, returns `[(0.0, audio_path)]`.
    """
    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be positive")

    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        with wave.open(str(audio_path), "rb") as src:
            params = src.getparams()
            frame_rate = params.framerate
            total_frames = params.nframes
            if frame_rate <= 0 or total_frames <= 0:
                raise ValueError(f"Invalid WAV file: {audio_path}")

            total_duration = total_frames / float(frame_rate)
            if total_duration <= chunk_duration_sec:
                return [(0.0, audio_path)]

            target_dir = Path(out_dir) if out_dir is not None else audio_path.parent
            target_dir.mkdir(parents=True, exist_ok=True)

            frames_per_chunk = max(1, int(round(chunk_duration_sec * frame_rate)))
            chunks: list[tuple[float, Path]] = []
            chunk_idx = 0
            frame_cursor = 0

            while frame_cursor < total_frames:
                frames_to_read = min(frames_per_chunk, total_frames - frame_cursor)
                raw_frames = src.readframes(frames_to_read)
                offset_sec = round(frame_cursor / float(frame_rate), 2)
                chunk_path = target_dir / f"chunk_{chunk_idx:04d}.wav"

                with wave.open(str(chunk_path), "wb") as dst:
                    dst.setparams(params)
                    dst.writeframes(raw_frames)

                chunks.append((offset_sec, chunk_path))
                frame_cursor += frames_to_read
                chunk_idx += 1

            return chunks
    except wave.Error:
        # Fallback to ffmpeg segmentation for non-standard WAV/audio containers
        target_dir = Path(out_dir) if out_dir is not None else audio_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(target_dir / "chunk_%04d.wav")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "segment",
                "-segment_time",
                str(int(math.ceil(chunk_duration_sec))),
                pattern,
            ],
            check=True,
        )
        produced = sorted(target_dir.glob("chunk_*.wav"))
        chunks = []
        offset = 0.0
        for chunk_path in produced:
            chunks.append((round(offset, 2), chunk_path))
            offset += get_wav_duration_seconds(chunk_path)
        return chunks


def extract_word_annotations(response: Any) -> list[dict[str, Any]]:
    """Extract `word_info` annotations from an Interactions API transcription response."""
    words: list[dict[str, Any]] = []
    steps = getattr(response, "steps", None) or []
    for step in steps:
        contents = getattr(step, "content", None) or []
        for content in contents:
            annotations = getattr(content, "annotations", None) or []
            for annotation in annotations:
                ann_type = (
                    annotation.get("type")
                    if isinstance(annotation, dict)
                    else getattr(annotation, "type", None)
                )
                if ann_type != "word_info":
                    continue
                text = (
                    annotation.get("text", "")
                    if isinstance(annotation, dict)
                    else getattr(annotation, "text", "") or ""
                )
                start_raw = (
                    annotation.get("start_offset")
                    if isinstance(annotation, dict)
                    else getattr(annotation, "start_offset", None)
                )
                end_raw = (
                    annotation.get("end_offset")
                    if isinstance(annotation, dict)
                    else getattr(annotation, "end_offset", None)
                )
                start_sec = parse_google_duration(start_raw)
                end_sec = parse_google_duration(end_raw)
                if text and start_sec is not None and end_sec is not None:
                    words.append(
                        {
                            "text": str(text),
                            "start": round(start_sec, 2),
                            "end": round(max(end_sec, start_sec + 0.05), 2),
                        }
                    )
    return words


def group_words_into_segments(
    words: list[dict[str, Any]],
    *,
    max_pause_sec: float = 0.8,
    max_segment_sec: float = 6.0,
    max_chars: int = 38,
) -> list[dict[str, Any]]:
    """Group word-level timestamps into readable Japanese subtitle segments."""
    if not words:
        return []

    segments: list[dict[str, Any]] = []
    buf_texts: list[str] = []
    seg_start: float | None = None
    seg_end: float | None = None

    def flush() -> None:
        nonlocal buf_texts, seg_start, seg_end
        if not buf_texts or seg_start is None or seg_end is None:
            buf_texts = []
            seg_start = None
            seg_end = None
            return
        text = "".join(buf_texts).strip()
        if text:
            start_r = round(max(0.0, seg_start), 2)
            end_r = round(max(start_r + 0.1, seg_end), 2)
            segments.append({"start": start_r, "end": end_r, "text": text})
        buf_texts = []
        seg_start = None
        seg_end = None

    for word in words:
        w_text = str(word["text"])
        w_start = float(word["start"])
        w_end = float(word["end"])

        if seg_start is not None and seg_end is not None:
            pause = w_start - seg_end
            projected_len = sum(len(t) for t in buf_texts) + len(w_text)
            projected_dur = w_end - seg_start
            if pause >= max_pause_sec or projected_len > max_chars or projected_dur > max_segment_sec:
                flush()

        if seg_start is None:
            seg_start = w_start
        seg_end = max(seg_end or w_end, w_end)
        buf_texts.append(w_text)

        if w_text.endswith(_SENTENCE_END_CHARS):
            flush()

    flush()
    return segments


def _fallback_segments_from_text(text: str, duration_sec: float) -> list[dict[str, Any]]:
    """Split raw transcript text into evenly spaced segments if word timestamps are absent."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?])\s*", cleaned) if p.strip()]
    if not parts:
        parts = [cleaned]
    total_dur = max(duration_sec, len(parts) * 2.0)
    total_chars = max(1, sum(len(p) for p in parts))

    cursor = 0.0
    result: list[dict[str, Any]] = []
    for part in parts:
        share = max(0.5, total_dur * (len(part) / float(total_chars)))
        start_r = round(cursor, 2)
        end_r = round(cursor + share, 2)
        result.append({"start": start_r, "end": end_r, "text": part})
        cursor = end_r
    return result


def _create_genai_client(*, api_version: str | None = None) -> Any:
    """Create a `google.genai.Client` using GEMINI_API_KEY from environment."""
    from google import genai  # Imported lazily so pure helpers work without SDK installed

    api_key = os.environ.get("GEMINI_API_KEY")
    kwargs: dict[str, Any] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if api_version:
        kwargs["http_options"] = {"api_version": api_version}
    return genai.Client(**kwargs)


def transcribe_chunk_with_gemini(
    chunk_path: Path,
    *,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Transcribe a single WAV chunk using `gemini-transcribe-1` (`v1beta`, `verbatim`)."""
    genai_client = client or _create_genai_client(api_version="v1beta")
    audio_file = genai_client.files.upload(file=str(chunk_path))
    try:
        response = genai_client.interactions.create(
            model=TRANSCRIBE_MODEL,
            input=[
                {
                    "type": "audio",
                    "uri": audio_file.uri,
                    "mime_type": getattr(audio_file, "mime_type", None) or "audio/wav",
                }
            ],
            generation_config={
                "transcription_config": {
                    "mode": {
                        "type": "verbatim",
                        "timestamp_granularities": ["word"],
                    },
                    "language_codes": ["ja-JP"],
                }
            },
        )
    finally:
        file_name = getattr(audio_file, "name", None)
        if file_name:
            try:
                genai_client.files.delete(name=file_name)
            except Exception:
                pass

    words = extract_word_annotations(response)
    if words:
        return group_words_into_segments(words)

    duration_sec = get_wav_duration_seconds(chunk_path)
    return _fallback_segments_from_text(getattr(response, "output_text", "") or "", duration_sec)


def annotate_segments_with_gemini(
    raw_segments: list[dict[str, Any]],
    *,
    client: Any | None = None,
    batch_size: int = DEFAULT_ANNOTATION_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Annotate timed Japanese segments with `zhTW` and `rubySegments` using `gemini-4-hydrogen`."""
    if not raw_segments:
        return []

    genai_client = client or _create_genai_client()
    annotated: list[dict[str, Any]] = []

    for batch_start in range(0, len(raw_segments), batch_size):
        batch = raw_segments[batch_start : batch_start + batch_size]
        payload = [
            {"index": idx, "text": seg["text"]}
            for idx, seg in enumerate(batch)
        ]
        prompt = (
            "Annotate the following Japanese subtitle lines into Traditional Chinese (zhTW) "
            "and rubySegments:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        interaction = genai_client.interactions.create(
            model=ANNOTATE_MODEL,
            system_instruction=ANNOTATION_SYSTEM_INSTRUCTION,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": AnnotatedBatchResponse.model_json_schema(),
            },
            generation_config={"temperature": 0.1},
        )

        parsed = AnnotatedBatchResponse.model_validate_json(interaction.output_text or "{}")
        by_index = {item.index: item for item in parsed.segments}

        for idx, orig in enumerate(batch):
            item = by_index.get(idx)
            if item is not None and item.rubySegments:
                ruby_list = [r.model_dump(exclude_none=True) for r in item.rubySegments]
                zh_tw = item.zhTW.strip()
                text_val = orig["text"].strip()
            else:
                ruby_list = [{"surface": orig["text"].strip()}]
                zh_tw = ""
                text_val = orig["text"].strip()

            annotated.append(
                {
                    "start": orig["start"],
                    "end": orig["end"],
                    "text": text_val,
                    "zhTW": zh_tw,
                    "rubySegments": ruby_list,
                }
            )

    return annotated


def run_pipeline(
    video_id: str,
    audio_path: Path | str,
    repo_root: Path | str,
    *,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
) -> Path:
    """Execute full chunked transcription, annotation, merge, validation, and atomic JSON write."""
    vid = validate_video_id(video_id)
    audio = Path(audio_path)
    out_path = subtitle_filepath(repo_root, vid)

    transcribe_client = _create_genai_client(api_version="v1beta")
    annotate_client = _create_genai_client()

    with tempfile.TemporaryDirectory(prefix="ytsubkana_chunks_") as tmp_dir:
        chunks = split_wav_into_chunks(
            audio,
            chunk_duration_sec=chunk_duration_sec,
            out_dir=Path(tmp_dir),
        )
        chunk_outputs: list[tuple[float, list[dict[str, Any]]]] = []
        for offset_sec, chunk_path in chunks:
            raw_segs = transcribe_chunk_with_gemini(chunk_path, client=transcribe_client)
            annotated_segs = annotate_segments_with_gemini(raw_segs, client=annotate_client)
            chunk_outputs.append((offset_sec, annotated_segs))

    merged = merge_chunked_segments(chunk_outputs)
    if not merged:
        raise RuntimeError(f"No speech segments produced for videoId={vid}")

    document = validate_and_compact_document(
        {
            "videoId": vid,
            "version": 1,
            "segments": merged,
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".json.tmp")
    tmp_out.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_out.replace(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe 16kHz mono audio with Gemini and write validated YTSubKana JSON."
    )
    parser.add_argument("--video-id", required=True, help="11-character YouTube videoId")
    parser.add_argument("--audio", required=True, help="Path to 16kHz mono PCM WAV file")
    parser.add_argument("--repo-root", default=".", help="Root path of ytsubkana-subtitles repo")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_CHUNK_DURATION_SEC,
        help="Chunk duration in seconds for long audio recordings (default: 600)",
    )
    args = parser.parse_args(argv)

    out_path = run_pipeline(
        video_id=args.video_id,
        audio_path=args.audio,
        repo_root=args.repo_root,
        chunk_duration_sec=args.chunk_seconds,
    )
    print(f"Wrote validated subtitle file: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
