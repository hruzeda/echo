from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from fastapi import BackgroundTasks, HTTPException

from app.main import (
    LyricsAlignmentError,
    SeparateRequest,
    _lyrics_segments,
    _transcribe_to_srt,
    separate_stems,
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


class TranscriptionTests(unittest.TestCase):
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
            patch("app.main.torch.cuda.is_available", return_value=False),
            patch("app.main.whisperx.load_audio", return_value=[0] * 32000),
            patch("app.main.whisperx.load_model", return_value=model),
            patch("app.main.whisperx.load_align_model", return_value=(Mock(), {})),
            patch("app.main.whisperx.align", return_value=aligned) as align,
        ):
            output = Path(tmp) / "vocals.srt"
            _transcribe_to_srt(Path(tmp) / "vocals.mp3", output, "Hello world")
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
            patch("app.main.torch.cuda.is_available", return_value=False),
            patch("app.main.whisperx.load_audio", return_value=[0] * 16000),
            patch("app.main.whisperx.load_model", return_value=model),
            patch("app.main.whisperx.load_align_model", return_value=(Mock(), {})),
            patch("app.main.whisperx.align", return_value=aligned),
            self.assertRaises(HTTPException) as error,
        ):
            _transcribe_to_srt(Path(tmp) / "vocals.mp3", Path(tmp) / "out.srt", "hello")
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

            def write_srt(audio_path, output_path, lyrics):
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
                await background()


if __name__ == "__main__":
    unittest.main()
