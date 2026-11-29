from __future__ import annotations

from contextlib import asynccontextmanager
import copy
import logging
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, cast
from urllib.parse import urlparse
import zipfile

from fastapi import (
    BackgroundTasks,
    FastAPI,
    HTTPException,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    import yt_dlp
except Exception:  # pragma: no cover
    yt_dlp = None

try:
    import whisper
    import whisper.utils
except Exception:  # pragma: no cover
    whisper = None
    whisper.utils = None  # type: ignore[attr-defined]


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper().strip()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


_configure_logging()
logger = logging.getLogger("echo")


def _ensure_venv_scripts_on_path() -> None:
    try:
        scripts_dir = str(Path(sys.executable).resolve().parent)
    except Exception:
        return

    existing_path = os.environ.get("PATH", "")
    if scripts_dir and scripts_dir not in existing_path.split(os.pathsep):
        os.environ["PATH"] = scripts_dir + os.pathsep + existing_path


_ensure_venv_scripts_on_path()


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Stem Separator API starting")
    logger.info("Separator tools on PATH: %s", _available_separators())
    cookie_path = _resolve_cookiefile_path()
    if cookie_path:
        logger.info("yt-dlp cookies enabled: %s", cookie_path)
    else:
        logger.info(
            "yt-dlp cookies not configured (set YDL_COOKIES_FILE "
            "or place cookies.txt in the working directory)"
        )
    yield
    logger.info("Stem Separator API shutting down")


app = FastAPI(title="Stem Separator API", lifespan=lifespan)

SUPPORTED_EXTENSIONS = {".mp3"}


def _available_separators() -> list[str]:
    separators: list[str] = []
    if shutil.which("demucs"):
        separators.append("demucs")
    logger.debug("Available separators: %s", separators)
    return separators


def _run_separator(tool: str, input_path: Path, output_dir: Path) -> Path:
    match tool:
        case "demucs":
            cmd = [
                "demucs",
                "-n",
                "htdemucs",
                "--two-stems=vocals",
                "--mp3",
                "--mp3-preset=2",
                "-o",
                str(output_dir),
                str(input_path),
            ]
            start = time.perf_counter()
            logger.info("Running separator '%s'", tool)
            logger.debug("Command: %s", " ".join(cmd))
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(
                "Separator '%s' finished in %.2fs",
                tool,
                time.perf_counter() - start,
            )
            return output_dir / "htdemucs" / input_path.stem
        case _:
            raise ValueError(f"Unknown separator tool: {tool}")


def _transcribe_to_srt(audio_path: Path, output_srt: Path) -> None:
    if whisper is None:
        logger.warning("Whisper not available; skipping transcription")
        return

    logger.info("Transcribing audio with Whisper: %s", audio_path)
    start = time.perf_counter()

    try:
        model = whisper.load_model("base")  # type: ignore[attr-defined]
        result = model.transcribe(  # type: ignore[attr-defined]
            str(audio_path), language="en", word_timestamps=True
        )

        with output_srt.open("w", encoding="utf-8") as f:
            writer = whisper.utils.WriteSRT(str(output_srt.parent))  # type: ignore[attr-defined]
            writer.write_result(result, f, {"max_words_per_line": 1})  # type: ignore[attr-defined]

        logger.info(
            "Transcription complete (%.2fs): %s",
            time.perf_counter() - start,
            output_srt,
        )
    except Exception as exc:
        logger.error("Whisper transcription failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Audio transcription failed: {str(exc)[:200]}",
        ) from exc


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


def _zip_directory(source_dir: Path, zip_path: Path) -> None:
    logger.info("Creating zip: %s", zip_path)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in source_dir.rglob("*"):
            if file_path.is_file():
                zip_file.write(file_path, file_path.relative_to(source_dir))
    logger.info("Zip created (%s)", zip_path)


def _rmtree_onerror(func, path_str, exc_info) -> None:
    try:
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)
    except Exception:
        pass


def _cleanup(path: Path, attempts: int = 8, base_delay_seconds: float = 0.25) -> None:
    for attempt in range(attempts):
        try:
            shutil.rmtree(path, onerror=_rmtree_onerror)
            logger.debug("Cleaned up work dir: %s", path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == attempts - 1:
                logger.warning(
                    "Failed to cleanup %s after %d attempts (PermissionError)",
                    path,
                    attempts,
                )
                return
            time.sleep(base_delay_seconds * (attempt + 1))


def _materialize_input_audio(request_id: str, url: str, work_dir: Path) -> Path:
    if not url.strip():
        raise HTTPException(status_code=400, detail="Provide a 'url'.")

    input_path = _download_mp3_from_url(url, work_dir)
    logger.info("[%s] Downloaded URL audio to %s", request_id, input_path)
    return input_path


def _select_separator_and_run(
    request_id: str,
    separators: list[str],
    input_path: Path,
    output_dir: Path,
) -> Path:
    error_messages: list[str] = []
    for separator in separators:
        try:
            logger.info("[%s] Trying separator: %s", request_id, separator)
            stems_dir = _run_separator(separator, input_path, output_dir)
            logger.info("[%s] Separator succeeded: %s", request_id, separator)
            return stems_dir
        except subprocess.CalledProcessError as exc:
            stdout_preview = (exc.stdout or "").strip()[:2000]
            stderr_preview = (exc.stderr or "").strip()[:2000]
            logger.error(
                "[%s] %s failed (returncode=%s). stderr=%r stdout=%r",
                request_id,
                separator,
                exc.returncode,
                stderr_preview,
                stdout_preview,
            )
            error_messages.append(f"{separator} failed (returncode={exc.returncode})")

    logger.error(
        "[%s] All separators failed: %s",
        request_id,
        "; ".join(error_messages),
    )
    raise HTTPException(
        status_code=500,
        detail="Separation failed: " + "; ".join(error_messages),
    )


class SeparateRequest(BaseModel):
    url: str


@app.post("/separate")
async def separate_stems(
    background_tasks: BackgroundTasks,
    payload: SeparateRequest,
) -> FileResponse:
    request_id = os.urandom(6).hex()

    parsed = urlparse(payload.url.strip())

    logger.info("[%s] /separate called: url=%s", request_id, parsed.geturl())

    separators = _available_separators()
    if not separators:
        logger.error("[%s] No separator tool found on PATH", request_id)
        raise HTTPException(
            status_code=500,
            detail="No separator tool found. Install demucs.",
        )

    work_dir = Path(tempfile.mkdtemp(prefix="stems-"))
    logger.info("[%s] Created work dir: %s", request_id, work_dir)
    background_tasks.add_task(_cleanup, work_dir)

    input_path = _materialize_input_audio(request_id, payload.url, work_dir)

    output_dir = work_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    stems_dir = _select_separator_and_run(
        request_id,
        separators,
        input_path,
        output_dir,
    )

    if not stems_dir.exists():
        logger.error("[%s] Stems directory missing: %s", request_id, stems_dir)
        raise HTTPException(
            status_code=500,
            detail="Separator did not produce stems directory.",
        )

    vocals_path = stems_dir / "vocals.mp3"
    if vocals_path.exists():
        srt_path = stems_dir / "vocals.srt"
        logger.info("[%s] Transcribing vocals to SRT", request_id)
        _transcribe_to_srt(vocals_path, srt_path)
    else:
        logger.warning("[%s] Vocals file not found at %s", request_id, vocals_path)

    zip_path = work_dir / "stems.zip"
    logger.info("[%s] Zipping stems from %s", request_id, stems_dir)
    _zip_directory(stems_dir, zip_path)
    logger.info("[%s] Returning zip: %s", request_id, zip_path)

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="stems.zip",
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
