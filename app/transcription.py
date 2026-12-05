from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from difflib import SequenceMatcher
import gc
import logging
import math
from pathlib import Path
import re
from statistics import median
import time
from typing import Any, Literal

from fastapi import HTTPException
import torch
import whisperx
from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH
from whisperx.utils import LANGUAGES, WriteSRT

logger = logging.getLogger("echo")

WHISPER_LANGUAGES = frozenset(LANGUAGES) & (
    DEFAULT_ALIGN_MODELS_HF.keys() | DEFAULT_ALIGN_MODELS_TORCH.keys()
)
QWEN_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "es": "Spanish",
}


class LyricsAlignmentError(ValueError):
    pass


def _normalized_word(word: str) -> str:
    return "".join(re.findall(r"\w+", word.casefold()))


def _lyrics_segments(
    lyrics: str,
    segments: list[dict[str, Any]],
    duration: float,
    *,
    max_section_seconds: float = 35,
    trim_padding_to_limit: bool = False,
) -> list[dict[str, Any]]:
    lyric_words = lyrics.split()
    detected_words: list[str] = []
    detected_segments: list[int] = []
    for index, segment in enumerate(segments):
        for word in segment["text"].split():
            detected_words.append(word)
            detected_segments.append(index)

    matcher = SequenceMatcher(
        None,
        [_normalized_word(word) for word in lyric_words],
        [_normalized_word(word) for word in detected_words],
        autojunk=False,
    )
    anchors = [
        (block.a + offset, detected_segments[block.b + offset])
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
        if _normalized_word(lyric_words[block.a + offset])
    ]
    if not anchors or len(anchors) * 2 < len(lyric_words):
        raise LyricsAlignmentError(
            "Could not match enough supplied lyrics to the vocal audio"
        )

    groups: list[tuple[int, list[str]]] = []
    anchor_index = 0
    for index, word in enumerate(lyric_words):
        while anchor_index + 1 < len(anchors) and abs(
            anchors[anchor_index + 1][0] - index
        ) < abs(anchors[anchor_index][0] - index):
            anchor_index += 1
        segment_index = anchors[anchor_index][1]
        if not groups or groups[-1][0] != segment_index:
            groups.append((segment_index, []))
        groups[-1][1].append(word)

    result = []
    for index, words in groups:
        start = max(0.0, float(segments[index]["start"]) - 1.0)
        end = min(duration, float(segments[index]["end"]) + 1.0)
        if trim_padding_to_limit and end - start > max_section_seconds:
            speech_start = max(0.0, float(segments[index]["start"]))
            speech_end = min(duration, float(segments[index]["end"]))
            if speech_end - speech_start > max_section_seconds:
                raise LyricsAlignmentError(
                    "A lyric section is too long to align safely"
                )
            excess = end - start - max_section_seconds
            left_trim = min(speech_start - start, excess / 2)
            right_trim = min(end - speech_end, excess - left_trim)
            left_trim = excess - right_trim
            start += left_trim
            end -= right_trim
        if end - start > max_section_seconds and not (
            trim_padding_to_limit
            and math.isclose(end - start, max_section_seconds, rel_tol=0, abs_tol=1e-9)
        ):
            raise LyricsAlignmentError("A lyric section is too long to align safely")
        result.append({"start": start, "end": end, "text": " ".join(words)})
    for previous, current in zip(result, result[1:], strict=False):
        if previous["end"] > current["start"]:
            boundary = (previous["end"] + current["start"]) / 2
            previous["end"] = boundary
            current["start"] = boundary
    return result


def _estimate_lyric_lines(
    lyrics: str, segments: list[dict[str, Any]], duration: float
) -> list[dict[str, Any]]:
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    lyric_words = [word for line in lines for word in line.split()]
    normalized = [_normalized_word(word) for word in lyric_words]
    counts = Counter(normalized)
    reference = [
        (index, word)
        for index, word in enumerate(normalized)
        if word and counts[word] < 4
    ]
    detected = []
    rates = []
    for segment in segments:
        words = segment["text"].split()
        start, end = float(segment["start"]), float(segment["end"])
        if not words or not 0 <= start < end <= duration:
            continue
        rates.append((end - start) / len(words))
        for index, word in enumerate(words):
            token = _normalized_word(word)
            if token and 0 < counts[token] < 4:
                time = start + (end - start) * (index + 0.5) / len(words)
                detected.append((token, time))

    matcher = SequenceMatcher(
        None,
        [word for _, word in reference],
        [word for word, _ in detected],
        autojunk=False,
    )
    anchors = [
        (reference[block.a + offset][0] + 0.5, detected[block.b + offset][1])
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
    ]
    if len(anchors) < 2 or len({normalized[int(pos)] for pos, _ in anchors}) < 2:
        raise LyricsAlignmentError(
            "Not enough reliable anchors to estimate lyric lines"
        )
    if anchors[-1][1] <= anchors[0][1]:
        raise LyricsAlignmentError(
            "Not enough timing information to estimate lyric lines"
        )
    if any(
        left[1] > right[1] for left, right in zip(anchors, anchors[1:], strict=False)
    ):
        raise LyricsAlignmentError("Recognized lyric timestamps are out of order")

    rate = median(rates)
    first_pos, first_time = anchors[0]
    last_pos, last_time = anchors[-1]
    points = [(0.0, max(0.0, first_time - first_pos * rate)), *anchors]
    points.append(
        (
            float(len(lyric_words)),
            min(duration, last_time + (len(lyric_words) - last_pos) * rate),
        )
    )
    positions = [pos for pos, _ in points]

    def time_at(position: int) -> float:
        right = bisect_right(positions, position)
        if right == len(points):
            return points[-1][1]
        left_pos, left_time = points[right - 1]
        right_pos, right_time = points[right]
        return left_time + (right_time - left_time) * (position - left_pos) / (
            right_pos - left_pos
        )

    result = []
    index = 0
    for line in lines:
        line_words = line.split()
        end_index = index + len(line_words)
        start, end = time_at(index), time_at(end_index)
        if end <= start:
            raise LyricsAlignmentError("Could not estimate valid lyric line timings")
        words = []
        for offset, word in enumerate(line_words):
            word_start = time_at(index + offset)
            word_end = time_at(index + offset + 1)
            if word_end <= word_start:
                raise LyricsAlignmentError(
                    "Could not estimate valid lyric word timings"
                )
            words.append({"word": word, "start": word_start, "end": word_end})
        result.append({"start": start, "end": end, "text": line, "words": words})
        index = end_index
    return result


ALIGNMENT_WARNING = (
    "Strict lyric alignment failed. Subtitle word timings are estimates based on "
    "recognized lyrics; review them before use."
)


def _transcribe_to_srt(
    audio_path: Path,
    output_srt: Path,
    lyrics: str | None = None,
    model_name: Literal["whisperx", "qwen"] = "whisperx",
    language: str = "en",
) -> str | None:
    logger.info("Transcribing audio with %s: %s", model_name, audio_path)
    start = time.perf_counter()

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        audio = whisperx.load_audio(str(audio_path))
        if model_name == "qwen":
            from app.qwen import transcribe_and_align

            aligned = transcribe_and_align(audio, device, lyrics, language)
        else:
            model = whisperx.load_model(
                "base",
                device,
                compute_type="float16" if device == "cuda" else "int8",
                language=language,
            )
            result = model.transcribe(audio, batch_size=4)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            detected_segments = result["segments"]
            try:
                segments = detected_segments
                if lyrics is not None:
                    segments = _lyrics_segments(lyrics, segments, len(audio) / 16000)
                align_model, metadata = whisperx.load_align_model(
                    language_code=language, device=device
                )
                aligned = whisperx.align(segments, align_model, metadata, audio, device)
                aligned["language"] = language
                if lyrics is not None:
                    _validate_lyric_words(lyrics, aligned["word_segments"])
            except LyricsAlignmentError:
                if lyrics is None:
                    raise
                logger.warning("Strict lyric alignment failed; estimating line timings")
                aligned = {
                    "segments": _estimate_lyric_lines(
                        lyrics, detected_segments, len(audio) / 16000
                    ),
                    "language": language,
                    "alignment_warning": ALIGNMENT_WARNING,
                }

        if lyrics is not None and "alignment_warning" not in aligned:
            _validate_lyric_words(lyrics, aligned["word_segments"])

        with output_srt.open("w", encoding="utf-8") as f:
            writer = WriteSRT(str(output_srt.parent))
            writer.write_result(
                aligned,
                f,
                {"max_line_width": 1, "max_line_count": 1, "highlight_words": False},
            )

        logger.info(
            "Transcription complete (%.2fs): %s",
            time.perf_counter() - start,
            output_srt,
        )
        return aligned.get("alignment_warning")
    except LyricsAlignmentError as exc:
        logger.warning("Lyrics alignment failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("%s transcription failed", model_name)
        raise HTTPException(
            status_code=500,
            detail=f"Audio transcription failed: {str(exc)[:200]}",
        ) from exc


def _validate_lyric_words(lyrics: str, words: list[dict[str, Any]]) -> None:
    if [word["word"] for word in words] != lyrics.split() or any(
        "start" not in word or "end" not in word for word in words
    ):
        raise LyricsAlignmentError("Could not align every supplied lyric word")
