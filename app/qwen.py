from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch

from app.transcription import (
    ALIGNMENT_WARNING,
    LyricsAlignmentError,
    _estimate_lyric_lines,
    _lyrics_segments,
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 25
logger = logging.getLogger("echo")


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
    return Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=kwargs,
        max_inference_batch_size=1,
        max_new_tokens=1024,
        **kwargs,
    )


def _timed_words(items: Any, offset: float, duration: float) -> list[dict[str, Any]]:
    words = []
    for item in items:
        start = float(item.start_time)
        end = float(item.end_time)
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise ValueError("Qwen returned invalid word timestamps")
        if end > duration + 0.1:
            raise ValueError("Qwen returned timestamps outside the audio segment")
        words.append({"word": item.text, "start": start + offset, "end": end + offset})
    return words


def transcribe_and_align(
    audio: np.ndarray, device: str, lyrics: str | None
) -> dict[str, Any]:
    model = _load_model(device)
    detected_segments = []
    detected_words = []
    chunk_samples = CHUNK_SECONDS * SAMPLE_RATE

    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        result = model.transcribe(
            audio=(chunk, SAMPLE_RATE), language="English", return_time_stamps=True
        )[0]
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
            words = _align_lyrics(model, audio, lyrics, detected_segments)
        except LyricsAlignmentError:
            logger.warning("Strict lyric alignment failed; estimating line timings")
            return {
                "segments": _estimate_lyric_lines(
                    lyrics, detected_segments, len(audio) / SAMPLE_RATE
                ),
                "language": "en",
                "alignment_warning": ALIGNMENT_WARNING,
            }
    else:
        words = detected_words

    segments = (
        [{"start": words[0]["start"], "end": words[-1]["end"], "words": words}]
        if words
        else []
    )
    return {"segments": segments, "word_segments": words, "language": "en"}


def _align_lyrics(
    model: Any,
    audio: np.ndarray,
    lyrics: str,
    detected_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    segments = _lyrics_segments(lyrics, detected_segments, len(audio) / SAMPLE_RATE)
    words = []
    for segment in segments:
        start = int(segment["start"] * SAMPLE_RATE)
        end = min(len(audio), int(segment["end"] * SAMPLE_RATE))
        chunk = audio[start:end]
        result = model.forced_aligner.align(
            audio=(chunk, SAMPLE_RATE), text=segment["text"], language="English"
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
