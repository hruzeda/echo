FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PIP_NO_CACHE_DIR=1

# demucs depends on PyTorch; default PyPI torch wheels often pull large NVIDIA/CUDA
# runtime packages. Install CPU-only wheels by default to keep the image smaller.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN apt-get update \
	&& apt-get install -y --no-install-recommends ffmpeg \
	&& rm -rf /var/lib/apt/lists/*

# Copy only what's needed to install and run the service.
# (Keeps the image clean and improves build caching.)
COPY pyproject.toml README.md /app/
COPY app/ /app/app/

RUN pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} torch torchaudio && pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
