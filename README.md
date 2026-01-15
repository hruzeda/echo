# Stem Separator API

FastAPI service that accepts an MP3 upload and separates it into instrument stems
using `demucs` when available on the host.

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):
#   .\.venv\Scripts\Activate.ps1
# Windows (cmd.exe):
#   .\.venv\Scripts\activate.bat
# macOS/Linux:
#   source .venv/bin/activate
pip install -e .
```

For linting/formatting:

```bash
pip install -e ".[dev]"
ruff check --fix .
ruff format .
```

Install a separator tool (these are included in requirements.txt but can be installed
manually if preferred):

```bash
pip install demucs
```

## Run

```bash
uvicorn app.main:app --reload
```

Optional environment variables (used by URL downloads via `yt-dlp`):

```bash
# Increase network timeout for URL downloads (seconds)
set YOUTUBE_DL_TIMEOUT_SECONDS=900

# If YouTube returns 403/age-gate/consent issues, export cookies to a Netscape cookies.txt
# and point the server to it.
#
# cmd.exe:
#   set YDL_COOKIES_FILE=C:\\path\\to\\cookies.txt
# PowerShell:
#   $env:YDL_COOKIES_FILE = "C:\\path\\to\\cookies.txt"
#
# If YDL_COOKIES_FILE is not set, the server will also auto-detect ./cookies.txt
# from its working directory.
```

## Usage

```bash
curl -X POST "http://127.0.0.1:8000/separate" \
  -H "accept: application/zip" \
  -H "Content-Type: multipart/form-data" \
  -F "url=https://www.youtube.com/watch?v=VIDEO_ID" \
  --output stems.zip

curl -X POST "http://127.0.0.1:8000/separate" \
  -H "accept: application/zip" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/audio.mp3" \
  --output stems.zip
```
