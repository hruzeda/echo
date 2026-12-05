from __future__ import annotations

from collections.abc import Iterator
import logging
import math
from typing import Any

import numpy as np
import torch

from app.transcription import (
    ALIGNMENT_WARNING,
    QWEN_LANGUAGES,
    LyricsAlignmentError,
    _estimate_lyric_lines,
    _lyrics_segments,
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 180
BOUNDARY_SEARCH_SECONDS = 5
ENERGY_WINDOW_SECONDS = 0.1
MAX_LYRIC_SECTION_SECONDS = 180
MAX_NEW_TOKENS = 4096
logger = logging.getLogger("echo")


class QwenGenerationLimitError(RuntimeError):
    pass


def _guard_generation_limit(model: Any) -> None:
    generate = model.model.generate

    def checked_generate(*args: Any, **kwargs: Any) -> Any:
        result = generate(*args, **kwargs)
        if result.sequences.shape[1] - kwargs["input_ids"].shape[1] >= MAX_NEW_TOKENS:
            raise QwenGenerationLimitError("Qwen reached its transcription token limit")
        return result

    model.model.generate = checked_generate


def _load_model(device: str) -> Any:
    try:
        from qwen_asr import Qwen3ASRModel
    except ModuleNotFoundError as exc:
        if exc.name != "qwen_asr":
            raise
        raise RuntimeError(
            "Qwen is not installed. Install the project with the qwen extra."
        ) from exc

    kwargs = {
        "dtype": torch.float16 if device == "cuda" else torch.float32,
        "device_map": "cuda:0" if device == "cuda" else "cpu",
    }
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=kwargs,
        max_inference_batch_size=1,
        max_new_tokens=MAX_NEW_TOKENS,
        **kwargs,
    )
    _guard_generation_limit(model)
    return model


def _timed_words(items: Any, offset: float, duration: float) -> list[dict[str, Any]]:
    words = []
    for item in items:
        start = float(item.start_time)
        end = float(item.end_time)
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("Qwen returned invalid word timestamps")
        if end > duration + 0.1:
            raise ValueError("Qwen returned timestamps outside the audio segment")
        start = min(start, duration)
        end = min(end, duration)
        words.append({"word": item.text, "start": start + offset, "end": end + offset})
    return words


def _quiet_boundary(audio: np.ndarray, search_start: int, target: int) -> int:
    window_samples = int(ENERGY_WINDOW_SECONDS * SAMPLE_RATE)
    window_count = (target - search_start) // window_samples
    if not window_count:
        return target
    search_start = target - window_count * window_samples
    frames = audio[search_start:target].reshape(-1, window_samples)
    energy = np.mean(np.abs(frames), axis=1)
    # Choose the latest equally quiet window to avoid unnecessary short chunks.
    index = len(energy) - 1 - int(np.argmin(energy[::-1]))
    return search_start + (index + 1) * window_samples


def _audio_chunks(audio: np.ndarray) -> Iterator[tuple[np.ndarray, int]]:
    chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
    search_samples = BOUNDARY_SEARCH_SECONDS * SAMPLE_RATE
    start = 0
    while len(audio) - start > chunk_samples:
        target = start + chunk_samples
        end = _quiet_boundary(audio, target - search_samples, target)
        yield audio[start:end], start
        start = end
    if start < len(audio):
        yield audio[start:], start


def _transcribe_chunk(
    model: Any, chunk: np.ndarray, start: int, language: str
) -> Iterator[tuple[Any, np.ndarray, int]]:
    try:
        result = model.transcribe(
            audio=(chunk, SAMPLE_RATE),
            language=QWEN_LANGUAGES[language],
            return_time_stamps=True,
        )[0]
    except QwenGenerationLimitError:
        if len(chunk) < 2 * SAMPLE_RATE:
            raise
        target = len(chunk) // 2
        search_start = max(
            SAMPLE_RATE // 2, target - BOUNDARY_SEARCH_SECONDS * SAMPLE_RATE
        )
        boundary = _quiet_boundary(chunk, search_start, target)
        logger.warning(
            "Qwen reached its token limit for %.1fs of audio; retrying smaller chunks",
            len(chunk) / SAMPLE_RATE,
        )
        yield from _transcribe_chunk(model, chunk[:boundary], start, language)
        yield from _transcribe_chunk(
            model, chunk[boundary:], start + boundary, language
        )
        return
    yield result, chunk, start


def transcribe_and_align(
    audio: np.ndarray, device: str, lyrics: str | None, language: str = "en"
) -> dict[str, Any]:
    model = _load_model(device)
    detected_segments = []
    detected_words = []
    for original_chunk, original_start in _audio_chunks(audio):
        for result, chunk, start in _transcribe_chunk(
            model, original_chunk, original_start, language
        ):
            if not result.text.strip():
                continue
            if result.time_stamps is None or not len(result.time_stamps):
                raise ValueError("Qwen returned a transcript without word timestamps")
            words = _timed_words(
                result.time_stamps, start / SAMPLE_RATE, len(chunk) / SAMPLE_RATE
            )
            detected_words.extend(words)
            detected_segments.append(
                {
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "text": " ".join(word["word"] for word in words),
                }
            )

    if lyrics is not None:
        try:
            words = _align_lyrics(model, audio, lyrics, detected_segments, language)
        except LyricsAlignmentError:
            logger.warning("Strict lyric alignment failed; estimating line timings")
            return {
                "segments": _estimate_lyric_lines(
                    lyrics, detected_segments, len(audio) / SAMPLE_RATE
                ),
                "language": language,
                "alignment_warning": ALIGNMENT_WARNING,
            }
    else:
        words = detected_words

    segments = (
        [{"start": words[0]["start"], "end": words[-1]["end"], "words": words}]
        if words
        else []
    )
    return {"segments": segments, "word_segments": words, "language": language}


def _align_lyrics(
    model: Any,
    audio: np.ndarray,
    lyrics: str,
    detected_segments: list[dict[str, Any]],
    language: str,
) -> list[dict[str, Any]]:
    segments = _lyrics_segments(
        lyrics,
        detected_segments,
        len(audio) / SAMPLE_RATE,
        max_section_seconds=MAX_LYRIC_SECTION_SECONDS,
        trim_padding_to_limit=True,
    )
    words = []
    for segment in segments:
        start = int(segment["start"] * SAMPLE_RATE)
        end = min(
            len(audio),
            int(segment["end"] * SAMPLE_RATE),
            start + MAX_LYRIC_SECTION_SECONDS * SAMPLE_RATE,
        )
        chunk = audio[start:end]
        result = model.forced_aligner.align(
            audio=(chunk, SAMPLE_RATE),
            text=segment["text"],
            language=QWEN_LANGUAGES[language],
        )[0]
        try:
            aligned_words = _timed_words(
                result, start / SAMPLE_RATE, len(chunk) / SAMPLE_RATE
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LyricsAlignmentError(
                "Could not align every supplied lyric word"
            ) from exc
        original_words = segment["text"].split()
        tokenizer = model.forced_aligner.aligner_processor
        expected = [tokenizer.tokenize_space_lang(word) for word in original_words]
        if any(len(tokens) != 1 for tokens in expected) or [
            word["word"] for word in aligned_words
        ] != [tokens[0] for tokens in expected]:
            raise LyricsAlignmentError("Could not align every supplied lyric word")
        for word, original in zip(aligned_words, original_words, strict=True):
            word["word"] = original
        words.extend(aligned_words)
    return words
