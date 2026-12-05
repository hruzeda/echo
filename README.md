# Stem Separator API

FastAPI service that accepts a media URL (e.g. YouTube), downloads the audio via
`yt-dlp`, separates it into instrument stems using `demucs`, and creates
word-level vocal subtitles using WhisperX.

## Setup

Install [uv](https://docs.astral.sh/uv/) and FFmpeg, then run:

```bash
uv sync --python 3.12
```

WhisperX 3.8.6 supports Python 3.10–3.13 but requires PyTorch 2.8.
This project uses an **unsupported** PyTorch 2.10 dependency override to
address CVE-2026-24747. Only use trusted model files; the override is not a
guarantee against other vulnerabilities. The first run downloads model files.

To also enable the experimental Qwen3-ASR 1.7B and Qwen3 forced aligner:

```bash
uv sync --python 3.12 --extra qwen
```

Qwen downloads both model weights on first use and needs considerably more
memory than the default Whisper base model. A CUDA GPU is recommended; CPU
inference can be slow. The two backends' dependency compatibility with the
project's PyTorch override is not guaranteed by their upstream projects.

For linting/formatting:

```bash
uv sync --extra dev
uv run ruff check .
```

## Run

```bash
uv run uvicorn app.main:app --reload
```

## Docker

The Docker image runs the FastAPI app with Uvicorn on port 8000.

### Build

Build a smaller default image that uses CPU-only PyTorch wheels (recommended):

```bash
docker build -t echo:local-cpu .
```

Optional: build a CUDA-enabled image by choosing a supported uv PyTorch backend
that matches your host GPU driver/toolkit.

```bash
docker build -t echo:cuda --build-arg TORCH_BACKEND=cu128 .
```

Include the optional Qwen backend with `--build-arg WITH_QWEN=1`.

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

Media must be 15 minutes or shorter. Known longer videos and live streams are
rejected before download. When a source does not report its duration, the audio
is downloaded and measured before separation; such downloads may still consume
significant bandwidth and disk space.

```bash
curl -X POST "http://127.0.0.1:8000/separate" \
  -H "accept: application/zip" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}' \
  --output stems.zip
```

Optionally include `"lyrics"` in the JSON request to align supplied
lyrics instead of using the recognized text. The app still transcribes the
vocals to estimate section boundaries, so alignment can fail if recognition
differs substantially from the lyrics. Include repeated words and sections as
they occur in the recording. The response is a ZIP containing the MP3 stems and
`vocals.srt`, with one word per cue. Supplied lyric line breaks are not encoded
in the SRT; the cues retain the order and text of the supplied words.
Alignment is best-effort, particularly for singing; timestamps should be reviewed.
If strict alignment fails but enough recognized lyrics remain to estimate word
timings, the ZIP also contains `alignment-warning.txt`. Those timings are
interpolated estimates, not forced-aligned timestamps. If there are too few
usable anchors to estimate timings, the request fails with HTTP 422.

Set `"model": "qwen"` to use Qwen3-ASR and its forced aligner, or omit it
to use the existing `"whisperx"` default:

```json
{"url": "https://www.youtube.com/watch?v=VIDEO_ID", "model": "qwen"}
```

Both backends default to English. Set `"language"` to a lowercase language code,
for example `{"url": "...", "language": "pt"}` for Brazilian Portuguese.
The same language is used for transcription and alignment.

WhisperX accepts languages supported by both Whisper and its default alignment
models: `ar`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `eu`, `fa`, `fi`,
`fr`, `gl`, `he`, `hi`, `hr`, `hu`, `id`, `it`, `ja`, `ka`, `ko`, `lv`, `ml`,
`nl`, `nn`, `no`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `te`, `tl`,
`tr`, `uk`, `ur`, `vi`, and `zh`. WhisperX may download the language's
alignment model on first use.

Qwen supports `de`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `pt`, `ru`, `yue`
(Cantonese), and `zh`. Other languages are rejected with HTTP 422 rather than
switching models. Supplied lyrics are matched using whitespace-separated words;
alignment may fail for languages that do not use spaces between words.

Both backends divide audio into chunks. WhisperX uses voice activity detection;
Qwen chooses a low-energy boundary in the last five seconds of each chunk,
up to 180 seconds long. Quiet sections are not guaranteed to be silent, so
words near boundaries can still be missed. Supplied-lyric alignment sections
are limited to 35 seconds for WhisperX and 180 seconds for Qwen; these are
separate from the transcription chunk sizes.
Qwen's aligner normalizes punctuation; when lyrics are supplied, the original
words and punctuation are preserved. If Qwen reaches its 4096-token generation
limit, the app retries that chunk in smaller, low-energy-boundary pieces.
Long chunks can need more memory and retries can increase processing time.
