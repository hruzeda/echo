import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, HTTPException

from app.download import (
    MAX_MEDIA_DURATION_SECONDS,
    _check_audio_duration,
    _check_download_duration,
    _download_mp3_from_url,
)
from app.main import SeparateRequest, separate_stems


class DurationTests(unittest.TestCase):
    def test_metadata_limit_and_unknown_duration(self):
        _check_download_duration({"duration": MAX_MEDIA_DURATION_SECONDS})
        _check_download_duration({})
        with self.assertRaises(HTTPException) as error:
            _check_download_duration({"duration": MAX_MEDIA_DURATION_SECONDS + 1})
        self.assertEqual(error.exception.status_code, 413)

    def test_live_stream_is_rejected(self):
        with self.assertRaises(HTTPException) as error:
            _check_download_duration({"live_status": "is_live"})
        self.assertEqual(error.exception.status_code, 400)

    def test_real_ytdlp_filter_rejects_before_download(self):
        from yt_dlp import YoutubeDL

        with (
            YoutubeDL({"quiet": True, "match_filter": _check_download_duration}) as ydl,
            self.assertRaises(HTTPException) as error,
        ):
            ydl._match_entry({"duration": MAX_MEDIA_DURATION_SECONDS + 1})
        self.assertEqual(error.exception.status_code, 413)

    def test_downloaded_audio_duration_is_checked(self):
        for duration, status in [(900, None), (900.01, 413), ("N/A", 400)]:
            with self.subTest(duration=duration):
                result = subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=json.dumps({"format": {"duration": duration}}),
                )
                with patch("app.download.subprocess.run", return_value=result):
                    if status is None:
                        _check_audio_duration(Path("input.mp3"))
                    else:
                        with self.assertRaises(HTTPException) as error:
                            _check_audio_duration(Path("input.mp3"))
                        self.assertEqual(error.exception.status_code, status)

    def test_unknown_metadata_download_is_measured_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)

            def download(url, options):
                options["match_filter"]({})
                (work_dir / "input.webm").write_bytes(b"audio")

            with (
                patch("app.download._resolve_cookiefile_path", return_value=None),
                patch("app.download._download_with_ytdlp", side_effect=download),
                patch("app.download._check_audio_duration") as check,
                patch("app.download.subprocess.run") as convert,
            ):
                _download_mp3_from_url("https://example.com/audio", work_dir)
            check.assert_called_once_with(work_dir / "input.webm")
            convert.assert_called_once()


class CleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_download_cleans_temporary_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            work_dir.mkdir()
            with (
                patch("app.main.tempfile.mkdtemp", return_value=str(work_dir)),
                patch("app.main._available_separators", return_value=["demucs"]),
                patch(
                    "app.main._materialize_input_audio",
                    side_effect=HTTPException(status_code=413, detail="Too long"),
                ),
                patch("app.main._select_separator_and_run") as separator,
                self.assertRaises(HTTPException),
            ):
                await separate_stems(
                    BackgroundTasks(), SeparateRequest(url="https://example.com")
                )
            separator.assert_not_called()
            self.assertFalse(work_dir.exists())
