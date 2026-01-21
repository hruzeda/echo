# Stem Separator API

FastAPI service that accepts a media URL (e.g. YouTube), downloads the audio via
`yt-dlp`, and separates it into instrument stems using `demucs`.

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

## Docker

The Docker image runs the FastAPI app with Uvicorn on port 8000.

### Build

Build a smaller default image that uses CPU-only PyTorch wheels (recommended):

```bash
docker build -t echo:local-cpu .
```

Optional: build a CUDA-enabled image by pointing PyTorch installs at a CUDA wheel index.
Pick the CUDA version that matches your host GPU driver/toolkit.

```bash
docker build -t echo:cuda --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 .
```

### Run

Publish the container port to your machine so you can reach the API at `http://127.0.0.1:8000`:

```bash
docker run --rm -p 8000:8000 echo:local-cpu
```

Detached mode (run in background):

```bash
docker run -d --name echo -p 8000:8000 echo:local-cpu
docker logs -f echo
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

### yt-dlp + ffmpeg

`yt-dlp` uses FFmpeg for audio extraction. The Docker image installs `ffmpeg`/`ffprobe` so URL downloads work out of the box.

### Cookies (optional)

If YouTube requires cookies, mount a Netscape-format `cookies.txt` and point the server to it:

```bash
docker run --rm -p 8000:8000 \
  -e YDL_COOKIES_FILE=/cookies/cookies.txt \
  -v "${PWD}/cookies.txt:/cookies/cookies.txt:ro" \
  echo:local-cpu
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
  -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}' \
  --output stems.zip
```
