from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi import BackgroundTasks, HTTPException
import numpy as np
from pydantic import ValidationError
from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH

from app.main import SeparateRequest, separate_stems
from app.qwen import (
    MAX_NEW_TOKENS,
    SAMPLE_RATE,
    QwenGenerationLimitError,
    _align_lyrics,
    _audio_chunks,
    _guard_generation_limit,
    _timed_words,
    transcribe_and_align,
)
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

    def test_alignment_section_limit_depends_on_backend(self):
        segments = [{"start": 0.0, "end": 40.0, "text": "hello world"}]
        with self.assertRaises(LyricsAlignmentError):
            _lyrics_segments("hello world", segments, 50.0)
        result = _lyrics_segments(
            "hello world", segments, 50.0, max_section_seconds=180
        )
        self.assertEqual(result[0]["end"], 41.0)
        segments[0]["end"] = 181.0
        with self.assertRaises(LyricsAlignmentError):
            _lyrics_segments("hello world", segments, 200.0, max_section_seconds=180)

    def test_padding_is_trimmed_without_changing_whisper_guard(self):
        segments = [{"start": 10.1, "end": 189.6, "text": "hello world"}]
        result = _lyrics_segments(
            "hello world",
            segments,
            200,
            max_section_seconds=180,
            trim_padding_to_limit=True,
        )
        self.assertAlmostEqual(result[0]["end"] - result[0]["start"], 180)
        self.assertLessEqual(result[0]["start"], 10.1)
        self.assertGreaterEqual(result[0]["end"], 189.6)
        segments[0]["end"] = 190.2
        with self.assertRaises(LyricsAlignmentError):
            _lyrics_segments(
                "hello world",
                segments,
                200,
                max_section_seconds=180,
                trim_padding_to_limit=True,
            )
        segments[0]["end"] = 44.6
        with self.assertRaises(LyricsAlignmentError):
            _lyrics_segments("hello world", segments, 50)

    def test_padding_trim_handles_audio_edge(self):
        segments = [{"start": 0.1, "end": 179.9, "text": "hello world"}]
        result = _lyrics_segments(
            "hello world",
            segments,
            200,
            max_section_seconds=180,
            trim_padding_to_limit=True,
        )
        self.assertAlmostEqual(result[0]["start"], 0.1)
        self.assertAlmostEqual(result[0]["end"], 180.1)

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
    def test_passes_portuguese_to_qwen(self):
        aligned = {"segments": [], "word_segments": [], "language": "pt"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.transcription.whisperx.load_audio", return_value=[0] * 16000),
            patch("app.transcription.torch.cuda.is_available", return_value=False),
            patch("app.qwen.transcribe_and_align", return_value=aligned) as transcribe,
        ):
            _transcribe_to_srt(
                Path(tmp) / "vocals.mp3",
                Path(tmp) / "vocals.srt",
                model_name="qwen",
                language="pt",
            )
        self.assertEqual(transcribe.call_args.args[3], "pt")

    def test_whisper_uses_requested_language_for_transcription_and_alignment(self):
        model = Mock()
        model.transcribe.return_value = {
            "segments": [{"start": 0.0, "end": 1.0, "text": "olá"}]
        }
        aligned = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "words": [{"word": "olá", "start": 0.0, "end": 1.0}],
                }
            ],
            "word_segments": [{"word": "olá", "start": 0.0, "end": 1.0}],
        }
        for language in ("pt", "ar"):
            with (
                self.subTest(language=language),
                tempfile.TemporaryDirectory() as tmp,
                patch("app.transcription.torch.cuda.is_available", return_value=False),
                patch(
                    "app.transcription.whisperx.load_audio", return_value=[0] * 16000
                ),
                patch(
                    "app.transcription.whisperx.load_model", return_value=model
                ) as load,
                patch(
                    "app.transcription.whisperx.load_align_model",
                    return_value=(Mock(), {}),
                ) as load_align,
                patch("app.transcription.whisperx.align", return_value=aligned),
            ):
                output = Path(tmp) / "vocals.srt"
                _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, language=language)
                self.assertIn("olá", output.read_text(encoding="utf-8"))
                self.assertEqual(load.call_args.kwargs["language"], language)
                self.assertEqual(load_align.call_args.kwargs["language_code"], language)
                self.assertEqual(aligned["language"], language)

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

    def test_qwen_aligns_lyric_section_longer_than_35_seconds(self):
        segments = [{"start": 0.0, "end": 40.0, "text": "hello world"}]
        self.model.forced_aligner.align.return_value = [
            [self.item("hello", 2, 3), self.item("world", 39, 40)]
        ]
        words = _align_lyrics(
            self.model, np.zeros(42 * SAMPLE_RATE), "hello world", segments, "en"
        )
        self.assertEqual([word["word"] for word in words], ["hello", "world"])
        self.assertEqual(
            len(self.model.forced_aligner.align.call_args.kwargs["audio"][0]),
            41 * SAMPLE_RATE,
        )

    def test_qwen_aligns_full_length_section_without_excess_padding(self):
        segments = [{"start": 10.0, "end": 190.0, "text": "hello world"}]
        self.model.forced_aligner.align.return_value = [
            [self.item("hello", 1, 2), self.item("world", 178, 179)]
        ]
        _align_lyrics(
            self.model, np.zeros(200 * SAMPLE_RATE), "hello world", segments, "en"
        )
        self.assertEqual(
            len(self.model.forced_aligner.align.call_args.kwargs["audio"][0]),
            180 * SAMPLE_RATE,
        )

    def test_chunks_choose_quiet_boundary_and_preserve_audio(self):
        audio = np.ones(365 * SAMPLE_RATE, dtype=np.float32)
        audio[177 * SAMPLE_RATE : 178 * SAMPLE_RATE] = 0
        audio[355 * SAMPLE_RATE : 356 * SAMPLE_RATE] = 0
        chunks = list(_audio_chunks(audio))
        self.assertEqual(
            [offset for _, offset in chunks], [0, 178 * SAMPLE_RATE, 356 * SAMPLE_RATE]
        )
        self.assertTrue(all(len(chunk) <= 180 * SAMPLE_RATE for chunk, _ in chunks))
        np.testing.assert_array_equal(np.concatenate([c for c, _ in chunks]), audio)

    def test_chunks_without_quiet_sections_remain_bounded(self):
        audio = np.ones(190 * SAMPLE_RATE, dtype=np.float32)
        chunks = list(_audio_chunks(audio))
        self.assertEqual([offset for _, offset in chunks], [0, 180 * SAMPLE_RATE])
        self.assertEqual(sum(len(chunk) for chunk, _ in chunks), len(audio))

    def test_short_audio_is_one_unchanged_chunk(self):
        audio = np.arange(10 * SAMPLE_RATE, dtype=np.float32)
        chunks = list(_audio_chunks(audio))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][1], 0)
        np.testing.assert_array_equal(chunks[0][0], audio)

    def test_generation_limit_is_detected_before_decoding(self):
        model = SimpleNamespace(model=Mock())
        generate = model.model.generate
        normal = SimpleNamespace(sequences=np.zeros((1, MAX_NEW_TOKENS + 2)))
        generate.return_value = normal
        _guard_generation_limit(model)
        self.assertIs(model.model.generate(input_ids=np.zeros((1, 3))), normal)
        generate.return_value = SimpleNamespace(
            sequences=np.zeros((1, MAX_NEW_TOKENS + 3))
        )
        with self.assertRaises(QwenGenerationLimitError):
            model.model.generate(input_ids=np.zeros((1, 3)))

    def test_token_limit_retries_smaller_chunks_with_offsets(self):
        self.model.transcribe.side_effect = [
            QwenGenerationLimitError(),
            [SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 2)])],
            [SimpleNamespace(text="world", time_stamps=[self.item("world", 1, 2)])],
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(np.zeros(100 * SAMPLE_RATE), "cpu", None)
        self.assertEqual([w["start"] for w in result["word_segments"]], [1, 51])
        self.assertEqual(
            [
                len(call.kwargs["audio"][0])
                for call in self.model.transcribe.call_args_list
            ],
            [100 * SAMPLE_RATE, 50 * SAMPLE_RATE, 50 * SAMPLE_RATE],
        )

    def test_token_limit_fails_explicitly_when_chunk_cannot_be_split(self):
        self.model.transcribe.side_effect = QwenGenerationLimitError()
        with (
            patch("app.qwen._load_model", return_value=self.model),
            self.assertRaises(QwenGenerationLimitError),
        ):
            transcribe_and_align(np.zeros(SAMPLE_RATE), "cpu", None)

    def test_transcription_offsets_follow_quiet_boundaries(self):
        audio = np.ones(190 * SAMPLE_RATE, dtype=np.float32)
        audio[177 * SAMPLE_RATE : 178 * SAMPLE_RATE] = 0
        self.model.transcribe.side_effect = [
            [SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 2)])],
            [SimpleNamespace(text="world", time_stamps=[self.item("world", 1, 2)])],
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(audio, "cpu", None)
        self.assertEqual(result["word_segments"][1]["start"], 179)
        self.assertEqual(
            len(self.model.transcribe.call_args_list[0].kwargs["audio"][0]),
            178 * SAMPLE_RATE,
        )

    def test_chunk_timestamps_are_offset(self):
        self.model.transcribe.side_effect = [
            [SimpleNamespace(text="hello", time_stamps=[self.item("hello", 1, 2)])],
            [SimpleNamespace(text="world", time_stamps=[self.item("world", 1, 2)])],
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(np.zeros(190 * SAMPLE_RATE), "cpu", None)
        self.assertTrue(
            all(
                call.kwargs["return_time_stamps"]
                for call in self.model.transcribe.call_args_list
            )
        )
        self.assertEqual(
            result["word_segments"],
            [
                {"word": "hello", "start": 1.0, "end": 2.0},
                {"word": "world", "start": 181.0, "end": 182.0},
            ],
        )

    def test_portuguese_is_used_for_transcription_and_supplied_lyrics(self):
        self.model.transcribe.return_value = [
            SimpleNamespace(
                text="olá mundo",
                time_stamps=[self.item("olá", 1, 2), self.item("mundo", 3, 4)],
            )
        ]
        self.model.forced_aligner.align.return_value = [
            [self.item("olá", 1, 2), self.item("mundo", 3, 4)]
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(
                np.zeros(5 * SAMPLE_RATE), "cpu", "olá mundo", "pt"
            )
        self.assertEqual(
            self.model.transcribe.call_args.kwargs["language"], "Portuguese"
        )
        self.assertEqual(
            self.model.forced_aligner.align.call_args.kwargs["language"], "Portuguese"
        )
        self.assertEqual(result["language"], "pt")

    def test_qwen_uses_requested_alignment_language(self):
        self.model.transcribe.return_value = [
            SimpleNamespace(
                text="bonjour monde",
                time_stamps=[self.item("bonjour", 1, 2), self.item("monde", 3, 4)],
            )
        ]
        self.model.forced_aligner.align.return_value = [
            [self.item("bonjour", 1, 2), self.item("monde", 3, 4)]
        ]
        with patch("app.qwen._load_model", return_value=self.model):
            result = transcribe_and_align(
                np.zeros(5 * SAMPLE_RATE), "cpu", "bonjour monde", "fr"
            )
        self.assertEqual(self.model.transcribe.call_args.kwargs["language"], "French")
        self.assertEqual(
            self.model.forced_aligner.align.call_args.kwargs["language"], "French"
        )
        self.assertEqual(result["language"], "fr")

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
                np.zeros(190 * SAMPLE_RATE), "cpu", "Hello, world!"
            )
        self.assertTrue(
            all(
                call.kwargs["return_time_stamps"]
                for call in self.model.transcribe.call_args_list
            )
        )
        self.assertEqual(
            [w["word"] for w in result["word_segments"]], ["Hello,", "world!"]
        )
        self.assertEqual(result["word_segments"][0]["start"], 181)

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

    def test_rounding_at_end_of_chunk_is_clamped(self):
        words = _timed_words([self.item("hello", 4.99, 5.08)], 10, 5)
        self.assertEqual(words[0]["end"], 15)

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

            def write_srt(audio_path, output_path, lyrics, model, language):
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
                self.assertEqual(transcribe.call_args.args[4], "en")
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
                    background,
                    SeparateRequest(
                        url="https://example.com", model="qwen", language="pt"
                    ),
                )
                transcribe.assert_called_once_with(
                    stems / "vocals.mp3", stems / "vocals.srt", None, "qwen", "pt"
                )
                await background()

    def test_rejects_unknown_model(self):
        with self.assertRaises(ValidationError):
            SeparateRequest(url="https://example.com", model="unknown")

    def test_rejects_unknown_language(self):
        with self.assertRaises(ValidationError):
            SeparateRequest(url="https://example.com", language="unknown")

    def test_whisper_accepts_languages_with_default_alignment_models(self):
        for language in (
            DEFAULT_ALIGN_MODELS_HF.keys() | DEFAULT_ALIGN_MODELS_TORCH.keys()
        ):
            with self.subTest(language=language):
                request = SeparateRequest(url="https://example.com", language=language)
                self.assertEqual(request.language, language)

    def test_whisper_rejects_language_without_default_alignment_model(self):
        with self.assertRaisesRegex(ValidationError, "alignment"):
            SeparateRequest(url="https://example.com", language="th")

    def test_qwen_validates_aligner_language_independently_of_whisper(self):
        for language in (
            "zh",
            "en",
            "yue",
            "fr",
            "de",
            "it",
            "ja",
            "ko",
            "pt",
            "ru",
            "es",
        ):
            with self.subTest(language=language):
                request = SeparateRequest(
                    url="https://example.com", model="qwen", language=language
                )
                self.assertEqual(request.language, language)
        with self.assertRaisesRegex(ValidationError, "Qwen.*aligner"):
            SeparateRequest(url="https://example.com", model="qwen", language="ar")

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
