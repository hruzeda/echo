from __future__ import annotations

import logging
from pathlib import Path
import shutil
import subprocess
import time

from fastapi import HTTPException

logger = logging.getLogger("echo")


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
