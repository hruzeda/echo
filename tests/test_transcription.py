from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi import BackgroundTasks, HTTPException
import numpy as np
from pydantic import ValidationError

from app.main import SeparateRequest, separate_stems
from app.qwen import SAMPLE_RATE, transcribe_and_align
from app.transcription import (
    ALIGNMENT_WARNING,
    LyricsAlignmentError,
    _estimate_lyric_lines,
    _lyrics_segments,
    _transcribe_to_srt,
)


class LyricsSegmentsTests(unittest.TestCase):
    def test_uses_transcription_to_place_supplied_lyrics(self):
        segments = [
            {"start": 2.0, "end": 4.0, "text": "hello bright world"},
            {"start": 12.0, "end": 14.0, "text": "hello again"},
        ]
        result = _lyrics_segments("Hello bright world hello again", segments, 20.0)
        self.assertEqual(
            result,
            [
                {"start": 1.0, "end": 5.0, "text": "Hello bright world"},
                {"start": 11.0, "end": 15.0, "text": "hello again"},
            ],
        )

    def test_rejects_lyrics_without_enough_matching_words(self):
        segments = [{"start": 0.0, "end": 2.0, "text": "hello world"}]
        with self.assertRaises(LyricsAlignmentError):
            _lyrics_segments("hello entirely different text here", segments, 2.0)

    def test_estimates_repeated_lines_between_recognized_anchors(self):
        lyrics = "sunrise arrives\nla-la la-la la-la la-la la-la\nriver flows"
        segments = [
            {"start": 10.0, "end": 12.0, "text": "sunrise arrives"},
            {"start": 30.0, "end": 32.0, "text": "river flows"},
        ]
        result = _estimate_lyric_lines(lyrics, segments, 40.0)
        self.assertEqual([line["text"] for line in result], lyrics.splitlines())
        self.assertTrue(all(0 <= line["start"] < line["end"] <= 40 for line in result))
        self.assertEqual(
            [word["word"] for line in result for word in line["words"]],
            lyrics.split(),
        )
        self.assertLess(result[0]["end"], result[1]["end"])
        self.assertLess(result[1]["end"], result[2]["end"])

    def test_estimate_rejects_unrelated_or_repeated_only_lyrics(self):
        segments = [{"start": 0.0, "end": 4.0, "text": "something different"}]
        with self.assertRaises(LyricsAlignmentError):
            _estimate_lyric_lines("la la la la\nla la la la", segments, 5.0)


class TranscriptionTests(unittest.TestCase):
    def test_whisper_estimates_unmatched_vocalizations_with_warning(self):
        model = Mock()
        model.transcribe.return_value = {
            "segments": [
                {"start": 2.0, "end": 4.0, "text": "sunrise arrives"},
                {"start": 14.0, "end": 16.0, "text": "river flows"},
            ]
        }
        lyrics = "sunrise arrives\nla-la la-la la-la la-la la-la\nriver flows"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.transcription.whisperx.load_audio", return_value=[0] * 320000),
            patch("app.transcription.whisperx.load_model", return_value=model),
        ):
            output = Path(tmp) / "vocals.srt"
            warning = _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, lyrics)
            cues = output.read_text(encoding="utf-8").strip().split("\n\n")
        self.assertEqual(warning, ALIGNMENT_WARNING)
        self.assertEqual([cue.splitlines()[2] for cue in cues], lyrics.split())

    def test_supplied_lines_produce_word_cues_for_both_models(self):
        words = [
            {"word": "Hello,", "start": 0.2, "end": 0.5},
            {"word": "bright", "start": 0.8, "end": 1.0},
            {"word": "world!", "start": 1.1, "end": 1.5},
            {"word": "Hello", "start": 3.0, "end": 3.5},
            {"word": "again.", "start": 4.0, "end": 4.5},
        ]
        aligned = {
            "segments": [
                {"start": 0.2, "end": 1.0, "words": words[:2]},
                {"start": 1.1, "end": 4.5, "words": words[2:]},
            ],
            "word_segments": words,
            "language": "en",
        }
        lyrics = "Hello, bright world!\r\n\r\nHello again."
        model = Mock()
        model.transcribe.return_value = {
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "hello bright world hello again"}
            ]
        }
        for model_name in ("whisperx", "qwen"):
            with (
                self.subTest(model=model_name),
                tempfile.TemporaryDirectory() as tmp,
                patch(
                    "app.transcription.whisperx.load_audio", return_value=[0] * 80000
                ),
                patch("app.transcription.whisperx.load_model", return_value=model),
                patch(
                    "app.transcription.whisperx.load_align_model",
                    return_value=(Mock(), {}),
                ),
                patch("app.transcription.whisperx.align", return_value=aligned),
                patch("app.qwen.transcribe_and_align", return_value=aligned),
            ):
                output = Path(tmp) / "vocals.srt"
                _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, lyrics, model_name)
                cues = output.read_text(encoding="utf-8").strip().split("\n\n")

                self.assertEqual(
                    cues,
                    [
                        "1\n00:00:00,200 --> 00:00:00,500\nHello,",
                        "2\n00:00:00,800 --> 00:00:01,000\nbright",
                        "3\n00:00:01,100 --> 00:00:01,500\nworld!",
                        "4\n00:00:03,000 --> 00:00:03,500\nHello",
                        "5\n00:00:04,000 --> 00:00:04,500\nagain.",
                    ],
                )

    def test_without_lyrics_keeps_word_cues(self):
        words = [
            {"word": "Hello", "start": 0.2, "end": 0.5},
            {"word": "world", "start": 0.8, "end": 1.2},
        ]
        aligned = {
            "segments": [{"start": 0.2, "end": 1.2, "words": words}],
            "word_segments": words,
            "language": "en",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.transcription.whisperx.load_audio", return_value=[0] * 32000),
            patch("app.qwen.transcribe_and_align", return_value=aligned),
        ):
            output = Path(tmp) / "vocals.srt"
            _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, model_name="qwen")
            cues = output.read_text(encoding="utf-8").strip().split("\n\n")
        self.assertEqual([cue.splitlines()[2] for cue in cues], ["Hello", "world"])

    def test_native_writer_produces_one_word_per_cue(self):
        transcript = {
            "segments": [{"start": 0.0, "end": 2.0, "text": "hello world"}],
            "language": "en",
        }
        aligned = {
            "segments": [
                {
                    "start": 0.2,
                    "end": 1.2,
                    "words": [
                        {"word": "Hello", "start": 0.2, "end": 0.5},
                        {"word": "world", "start": 0.8, "end": 1.2},
                    ],
                }
            ],
            "word_segments": [
                {"word": "Hello", "start": 0.2, "end": 0.5},
                {"word": "world", "start": 0.8, "end": 1.2},
            ],
        }
        model = Mock()
        model.transcribe.return_value = transcript
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.transcription.torch.cuda.is_available", return_value=False),
            patch("app.transcription.whisperx.load_audio", return_value=[0] * 32000),
            patch("app.transcription.whisperx.load_model", return_value=model),
            patch(
                "app.transcription.whisperx.load_align_model", return_value=(Mock(), {})
            ),
            patch("app.transcription.whisperx.align", return_value=aligned) as align,
        ):
            output = Path(tmp) / "vocals.srt"
            _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, "Hello\nworld")
            cues = output.read_text(encoding="utf-8").strip().split("\n\n")

        self.assertEqual(len(cues), 2)
        self.assertEqual([cue.splitlines()[2] for cue in cues], ["Hello", "world"])
        self.assertEqual(align.call_args.args[0][0]["text"], "Hello world")

    def test_fails_if_a_supplied_word_has_no_timestamp(self):
        model = Mock()
        model.transcribe.return_value = {
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]
        }
        aligned = {"segments": [], "word_segments": [{"word": "hello"}]}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.transcription.torch.cuda.is_available", return_value=False),
            patch("app.transcription.whisperx.load_audio", return_value=[0] * 16000),
            patch("app.transcription.whisperx.load_model", return_value=model),
            patch(
                "app.transcription.whisperx.load_align_model", return_value=(Mock(), {})
            ),
            patch("app.transcription.whisperx.align", return_value=aligned),
            self.assertRaises(HTTPException) as error,
        ):
            _transcribe_to_srt(Path(tmp) / "vocals.mp3", Path(tmp) / "out.srt", "hello")
        self.assertEqual(error.exception.status_code, 422)


class QwenTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.forced_aligner.aligner_processor.tokenize_space_lang.side_effect = (
            lambda word: [word.strip(".,!?")] if word.strip(".,!?") else []
        )

    @staticmethod
    def item(word, start, end):
        return SimpleNamespace(text=word, start_time=start, end_time=end)

    def test_chunk_timestamps_are_offset(self):
        self.model.transcribe.side_effect = [
            [SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 2)])],
            [SimpleNamespace(text="world", time_stamps=[self.item("world", 1, 2)])],
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(np.zeros(30 * SAMPLE_RATE), "cpu", None)
        self.assertEqual(
            result["word_segments"],
            [
                {"word": "hello", "start": 1.0, "end": 2.0},
                {"word": "world", "start": 26.0, "end": 27.0},
            ],
        )

    def test_supplied_lyrics_keep_original_punctuation_and_offset(self):
        self.model.transcribe.side_effect = [
            [SimpleNamespace(text="", time_stamps=None)],
            [
                SimpleNamespace(
                    text="hello world",
                    time_stamps=[self.item("hello", 1, 2), self.item("world", 3, 4)],
                )
            ],
        ]
        self.model.forced_aligner.align.return_value = [
            [self.item("Hello", 1, 2), self.item("world", 3, 4)]
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(
                np.zeros(30 * SAMPLE_RATE), "cpu", "Hello, world!"
            )
        self.assertEqual(
            [w["word"] for w in result["word_segments"]], ["Hello,", "world!"]
        )
        self.assertEqual(result["word_segments"][0]["start"], 26)

    def test_missing_lyric_word_returns_estimated_lines_with_warning(self):
        self.model.transcribe.return_value = [
            SimpleNamespace(
                text="hello world",
                time_stamps=[self.item("hello", 1, 2), self.item("world", 3, 4)],
            )
        ]
        self.model.forced_aligner.align.return_value = [[self.item("hello", 1, 2)]]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(
                np.zeros(5 * SAMPLE_RATE), "cpu", "hello world"
            )
        self.assertEqual(result["alignment_warning"], ALIGNMENT_WARNING)
        self.assertEqual(result["segments"][0]["text"], "hello world")

    def test_invalid_timestamps_fail(self):
        self.model.transcribe.return_value = [
            SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 30)])
        ]
        with (
            patch("app.qwen._load_model", return_value=self.model),
            self.assertRaises(ValueError),
        ):
            transcribe_and_align(np.zeros(5 * SAMPLE_RATE), "cpu", None)

    def test_invalid_lyric_timestamps_return_422(self):
        self.model.transcribe.return_value = [
            SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 2)])
        ]
        self.model.forced_aligner.align.return_value = [[SimpleNamespace(text="hello")]]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "app.transcription.whisperx.load_audio", return_value=np.zeros(32000)
            ),
            patch("app.qwen._load_model", return_value=self.model),
            self.assertRaises(HTTPException) as error,
        ):
            _transcribe_to_srt(
                Path(tmp) / "vocals.mp3", Path(tmp) / "out.srt", "hello", "qwen"
            )
        self.assertEqual(error.exception.status_code, 422)


class SeparateEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_passes_lyrics_and_packages_the_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            work_dir.mkdir()
            stems = work_dir / "stems"
            stems.mkdir()
            (stems / "vocals.mp3").write_bytes(b"vocals")
            (stems / "no_vocals.mp3").write_bytes(b"instrumental")
            background = BackgroundTasks()

            def write_srt(audio_path, output_path, lyrics, model):
                output_path.write_text(lyrics, encoding="utf-8")

            with (
                patch("app.main.tempfile.mkdtemp", return_value=str(work_dir)),
                patch("app.main._available_separators", return_value=["demucs"]),
                patch("app.main._materialize_input_audio", return_value=Path("input")),
                patch("app.main._select_separator_and_run", return_value=stems),
                patch(
                    "app.main._transcribe_to_srt", side_effect=write_srt
                ) as transcribe,
            ):
                response = await separate_stems(
                    background,
                    SeparateRequest(url="https://example.com", lyrics="hello"),
                )
                with ZipFile(response.path) as archive:
                    self.assertEqual(archive.read("vocals.srt"), b"hello")
                self.assertEqual(transcribe.call_args.args[2], "hello")
                self.assertEqual(transcribe.call_args.args[3], "whisperx")
                await background()

    async def test_passes_qwen_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            stems = Path(tmp) / "stems"
            stems.mkdir()
            (stems / "vocals.mp3").write_bytes(b"vocals")
            background = BackgroundTasks()
            with (
                patch("app.main._available_separators", return_value=["demucs"]),
                patch("app.main._materialize_input_audio", return_value=Path("input")),
                patch("app.main._select_separator_and_run", return_value=stems),
                patch("app.main._transcribe_to_srt", return_value=None) as transcribe,
            ):
                await separate_stems(
                    background, SeparateRequest(url="https://example.com", model="qwen")
                )
                transcribe.assert_called_once_with(
                    stems / "vocals.mp3", stems / "vocals.srt", None, "qwen"
                )
                await background()

    def test_rejects_unknown_model(self):
        with self.assertRaises(ValidationError):
            SeparateRequest(url="https://example.com", model="unknown")

    async def test_estimated_alignment_warning_is_in_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            stems = Path(tmp) / "stems"
            stems.mkdir()
            (stems / "vocals.mp3").write_bytes(b"vocals")
            background = BackgroundTasks()
            with (
                patch("app.main._available_separators", return_value=["demucs"]),
                patch("app.main._materialize_input_audio", return_value=Path("input")),
                patch("app.main._select_separator_and_run", return_value=stems),
                patch("app.main._transcribe_to_srt", return_value=ALIGNMENT_WARNING),
            ):
                response = await separate_stems(
                    background, SeparateRequest(url="https://example.com", lyrics="hi")
                )
                with ZipFile(response.path) as archive:
                    warning = archive.read("alignment-warning.txt").decode()
                self.assertEqual(warning.strip(), ALIGNMENT_WARNING)
                await background()


if __name__ == "__main__":
    unittest.main()
