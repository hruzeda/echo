FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PIP_NO_CACHE_DIR=1

# Install CPU-only PyTorch wheels by default to keep the image smaller.
ARG TORCH_BACKEND=cpu
ARG WITH_QWEN=0

RUN apt-get update \
	&& apt-get install -y --no-install-recommends ffmpeg \
	&& rm -rf /var/lib/apt/lists/*

# Copy only what's needed to install and run the service.
# (Keeps the image clean and improves build caching.)
COPY pyproject.toml README.md torch-overrides.txt /app/
COPY app/ /app/app/

RUN pip install --no-cache-dir uv \
	&& if [ "$WITH_QWEN" = "1" ]; then \
		uv pip install --system --torch-backend "${TORCH_BACKEND}" \
			--overrides torch-overrides.txt --extra qwen .; \
	else \
		uv pip install --system --torch-backend "${TORCH_BACKEND}" \
			--overrides torch-overrides.txt .; \
	fi

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
