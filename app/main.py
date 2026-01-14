from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Dict, List, Optional
import zipfile

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

app = FastAPI(title="Stem Separator API")

SUPPORTED_EXTENSIONS = {".mp3"}


def _available_separators() -> List[str]:
    separators: List[str] = []
    if shutil.which("spleeter"):
        separators.append("spleeter")
    if shutil.which("demucs"):
        separators.append("demucs")
    return separators


def _run_separator(tool: str, input_path: Path, output_dir: Path) -> Path:
    if tool == "demucs":
        cmd = [
            "demucs",
            "-n",
            "htdemucs_6s",
            "-o",
            str(output_dir),
            str(input_path),
        ]
        subprocess.run(cmd, check=True)
        return output_dir / "htdemucs" / input_path.stem

    if tool == "spleeter":
        cmd = [
            "spleeter",
            "separate",
            "-p",
            "spleeter:5stems-16kHz",
            "-o",
            str(output_dir),
            str(input_path),
        ]
        subprocess.run(cmd, check=True)
        return output_dir / input_path.stem
    raise ValueError(f"Unknown separator tool: {tool}")


def _zip_directory(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in source_dir.rglob("*"):
            if file_path.is_file():
                zip_file.write(file_path, file_path.relative_to(source_dir))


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
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == attempts - 1:
                return
            time.sleep(base_delay_seconds * (attempt + 1))


@app.post("/separate")
async def separate_stems(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> FileResponse:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only MP3 files are supported.")

    separators = _available_separators()
    if not separators:
        raise HTTPException(
            status_code=500,
            detail="No separator tool found. Install demucs or spleeter.",
        )

    work_dir = Path(tempfile.mkdtemp(prefix="stems-"))
    background_tasks.add_task(_cleanup, work_dir)

    input_path = work_dir / f"input{extension}"

    with input_path.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    output_dir = work_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    error_messages: List[str] = []
    stems_dir: Optional[Path] = None
    for separator in separators:
        try:
            stems_dir = _run_separator(separator, input_path, output_dir)
            break
        except subprocess.CalledProcessError as exc:
            error_messages.append(f"{separator} failed: {exc}")

    if stems_dir is None:
        raise HTTPException(
            status_code=500,
            detail="Separation failed: " + "; ".join(error_messages),
        )

    if not stems_dir.exists():
        raise HTTPException(
            status_code=500,
            detail="Separator did not produce stems directory.",
        )

    zip_path = work_dir / "stems.zip"
    _zip_directory(stems_dir, zip_path)

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="stems.zip",
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}
