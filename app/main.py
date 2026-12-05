from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from typing import Literal
from urllib.parse import urlparse
import zipfile

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from app.download import _materialize_input_audio, _resolve_cookiefile_path
from app.separation import _available_separators, _select_separator_and_run
from app.transcription import QWEN_LANGUAGES, WHISPER_LANGUAGES, _transcribe_to_srt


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


class SeparateRequest(BaseModel):
    url: str
    lyrics: str | None = Field(default=None, min_length=1, max_length=10000)
    model: Literal["whisperx", "qwen"] = "whisperx"
    language: str = "en"

    @model_validator(mode="after")
    def validate_language(self) -> SeparateRequest:
        if self.model == "qwen" and self.language not in QWEN_LANGUAGES:
            raise ValueError(
                f"Language {self.language!r} is not supported by the Qwen aligner. "
                f"Supported codes: {', '.join(sorted(QWEN_LANGUAGES))}"
            )
        if self.model == "whisperx" and self.language not in WHISPER_LANGUAGES:
            raise ValueError(
                f"Language {self.language!r} is not supported by WhisperX "
                "transcription and default alignment. "
                f"Supported codes: {', '.join(sorted(WHISPER_LANGUAGES))}"
            )
        return self


@app.post("/separate")
async def separate_stems(
    background_tasks: BackgroundTasks,
    payload: SeparateRequest,
) -> FileResponse:
    request_id = os.urandom(6).hex()

    if payload.lyrics is not None and not payload.lyrics.strip():
        raise HTTPException(status_code=422, detail="Lyrics must not be blank")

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

    try:
        input_path = _materialize_input_audio(request_id, payload.url, work_dir)
    except Exception:
        _cleanup(work_dir)
        raise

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
        warning = _transcribe_to_srt(
            vocals_path, srt_path, payload.lyrics, payload.model, payload.language
        )
        if warning:
            (stems_dir / "alignment-warning.txt").write_text(
                warning + "\n", encoding="utf-8"
            )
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
