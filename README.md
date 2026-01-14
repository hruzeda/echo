# Stem Separator API

FastAPI service that accepts an MP3 upload and separates it into instrument stems
using `demucs` or `spleeter` when available on the host.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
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
# or
pip install spleeter
```

## Run

```bash
uvicorn app.main:app --reload
```

## Usage

```bash
curl -X POST "http://127.0.0.1:8000/separate" \
  -H "accept: application/zip" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/audio.mp3" \
  --output stems.zip
```
