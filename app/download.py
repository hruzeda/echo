from __future__ import annotations

import copy
import json
import logging
import math
import os
from pathlib import Path
import subprocess
from typing import Any, cast

from fastapi import HTTPException

try:
    import yt_dlp
except Exception:  # pragma: no cover
    yt_dlp = None

logger = logging.getLogger("echo")
MAX_MEDIA_DURATION_SECONDS = 15 * 60


def _format_downloader_error_detail(label: str, message: str) -> str:
    message_preview = message[:500] if message else "unknown error"
    if "403" in message_preview or "Forbidden" in message_preview:
        return (
            f"{label} failed: {message_preview} (YouTube may require cookies or may be "
            "blocked from this host; try setting YDL_COOKIES_FILE to a "
            "browser-exported "
            "cookies.txt (or place cookies.txt in the server working directory)"
        )
    return f"{label} failed: {message_preview}"


def _validate_netscape_cookie_file(cookie_path: Path) -> None:
    try:
        with cookie_path.open("r", encoding="utf-8", errors="ignore") as handle:
            head = (handle.read(256) or "").lstrip()
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Cookie file is configured but cannot be read. "
                f"Path={cookie_path!s} Error={exc}"
            ),
        ) from exc

    if not head:
        raise HTTPException(
            status_code=500,
            detail=f"Cookie file is empty: {cookie_path!s}",
        )

    if head.startswith("{") or head.startswith("["):
        raise HTTPException(
            status_code=500,
            detail=(
                "Cookie file does not look like Netscape cookies.txt format "
                "(looks like JSON). "
                "Re-export as a Netscape cookies.txt and try again. "
                f"Path={cookie_path!s}"
            ),
        )


def _resolve_cookiefile_path() -> Path | None:
    raw = os.getenv("YDL_COOKIES_FILE", "").strip()

    candidates: list[Path] = []
    if raw:
        candidates.append(Path(raw).expanduser())
    else:
        # Common case: cookies.txt is kept alongside the project and the server
        # is started from the repo root.
        candidates.append(Path.cwd() / "cookies.txt")
        # Fallback: one level above the app package.
        candidates.append(Path(__file__).resolve().parent.parent / "cookies.txt")

    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _check_download_duration(info: dict[str, Any], *, incomplete: bool = False) -> None:
    if incomplete:
        return
    if info.get("is_live") or info.get("live_status") == "is_live":
        raise HTTPException(status_code=400, detail="Live streams are not supported.")
    duration = info.get("duration")
    if (
        isinstance(duration, (int, float))
        and math.isfinite(duration)
        and duration > MAX_MEDIA_DURATION_SECONDS
    ):
        raise HTTPException(
            status_code=413, detail="Media exceeds the 15-minute limit."
        )


def _check_audio_duration(audio_path: Path) -> None:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(audio_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        duration = float(json.loads(result.stdout)["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid audio duration")
    except FileNotFoundError as exc:
        logger.error("ffprobe is not installed")
        raise HTTPException(
            status_code=500, detail="ffprobe is not installed."
        ) from exc
    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logger.warning("Unable to determine audio duration for %s: %s", audio_path, exc)
        raise HTTPException(
            status_code=400, detail="Unable to determine downloaded audio duration."
        ) from exc

    if duration > MAX_MEDIA_DURATION_SECONDS:
        raise HTTPException(
            status_code=413, detail="Media exceeds the 15-minute limit."
        )


def _download_with_ytdlp(url: str, base_opts: dict[str, Any]) -> None:
    if yt_dlp is None:
        raise HTTPException(
            status_code=500,
            detail="yt-dlp is not installed; URL downloads are unavailable.",
        )

    ydl_module = yt_dlp

    def _run(opts: dict[str, Any], desc: str) -> None:
        logger.info("Downloading audio via yt_dlp (%s)", desc)
        with ydl_module.YoutubeDL(cast(Any, opts)) as ydl:
            ydl.download([url])

    attempts: list[tuple[str, dict[str, Any]]] = []

    opts_251 = copy.deepcopy(base_opts)
    opts_251["format"] = "251"
    attempts.append(("format=251 (opus audio)", opts_251))

    opts_default = copy.deepcopy(base_opts)
    attempts.append(("format=bestaudio/best", opts_default))

    opts_default_m4a = copy.deepcopy(base_opts)
    opts_default_m4a["format"] = "bestaudio[ext=m4a]/bestaudio/best"
    attempts.append(("format=prefer-m4a", opts_default_m4a))

    opts_workaround = copy.deepcopy(base_opts)
    opts_workaround["format"] = "251/250/249/140/139/bestaudio/best"
    attempts.append(("fallback audio formats", opts_workaround))

    opts_android = copy.deepcopy(base_opts)
    opts_android.setdefault("extractor_args", {})
    opts_android["extractor_args"].setdefault("youtube", {})
    opts_android["extractor_args"]["youtube"]["player_client"] = ["android"]
    attempts.append(("android client=bestaudio/best", opts_android))

    opts_best = copy.deepcopy(base_opts)
    opts_best["format"] = "best"
    attempts.append(("format=best", opts_best))

    last_exc: Exception | None = None
    error_messages: list[str] = []
    for desc, opts in attempts:
        try:
            _run(opts, desc)
            return
        except Exception as exc:
            last_exc = exc
            msg = str(exc).strip()
            error_messages.append(f"{desc}: {msg}")
            if "Requested format is not available" in msg:
                continue
            raise

    combined = " | ".join(error_messages)[-2000:]
    raise RuntimeError(combined) from last_exc


def _download_mp3_from_url(url: str, work_dir: Path) -> Path:
    normalized_url = (url or "").strip()
    if not normalized_url:
        raise HTTPException(status_code=400, detail="Missing URL.")

    if not normalized_url.lower().startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail="URL must start with http:// or https://",
        )

    output_template = str(work_dir / "input.%(ext)s")
    socket_timeout_seconds = float(os.getenv("YOUTUBE_DL_TIMEOUT_SECONDS", "900"))

    user_agent = os.getenv(
        "YDL_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    )
    cookies_path = _resolve_cookiefile_path()
    cookies_file = str(cookies_path) if cookies_path else None

    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": socket_timeout_seconds,
        "retries": 3,
        "cachedir": False,
        "match_filter": _check_download_duration,
        "http_headers": {
            "User-Agent": user_agent,
            "Accept-Language": "en-US,en;q=0.9",
        },
    }

    if cookies_file:
        _validate_netscape_cookie_file(Path(cookies_file))
        base_opts["cookiefile"] = cookies_file

    try:
        _download_with_ytdlp(normalized_url, base_opts)
    except HTTPException:
        raise
    except Exception as exc:
        label = "yt_dlp"
        message = str(exc).strip()
        logger.error("%s failed: %r", label, message[:2000])
        raise HTTPException(
            status_code=400,
            detail=_format_downloader_error_detail(label, message),
        ) from exc

    audio_path = work_dir / "input.mp3"
    if audio_path.exists():
        _check_audio_duration(audio_path)
        return audio_path

    candidates = sorted(
        work_dir.glob("*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise HTTPException(
            status_code=500,
            detail="youtube-dl completed but no audio was downloaded.",
        )

    downloaded_path = candidates[0]
    _check_audio_duration(downloaded_path)
    if downloaded_path.suffix.lower() == ".mp3":
        return downloaded_path

    logger.info("Converting downloaded audio to MP3: %s", downloaded_path)
    mp3_path = work_dir / "input.mp3"
    cmd = [
        "ffmpeg",
        "-i",
        str(downloaded_path),
        "-q:a",
        "5",
        "-y",
        str(mp3_path),
    ]
    logger.debug("FFmpeg command: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
        logger.info("Audio converted to MP3: %s", mp3_path)
        return mp3_path
    except subprocess.CalledProcessError as exc:
        stderr_preview = (exc.stderr or "").strip()[:500]
        logger.error("FFmpeg conversion failed: %s", stderr_preview)
        raise HTTPException(
            status_code=500,
            detail=f"Audio conversion to MP3 failed: {stderr_preview}",
        ) from exc
    except FileNotFoundError as exc:
        logger.error("FFmpeg not found")
        raise HTTPException(
            status_code=500,
            detail="FFmpeg is not installed; audio conversion is unavailable.",
        ) from exc


def _materialize_input_audio(request_id: str, url: str, work_dir: Path) -> Path:
    if not url.strip():
        raise HTTPException(status_code=400, detail="Provide a 'url'.")

    input_path = _download_mp3_from_url(url, work_dir)
    logger.info("[%s] Downloaded URL audio to %s", request_id, input_path)
    return input_path
