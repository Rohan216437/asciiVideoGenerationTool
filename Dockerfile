# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
COPY assets/fonts /app/assets/fonts
RUN npm run build

FROM python:3.11-slim-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgomp1 fonts-noto-core fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*
# yt-dlp needs a JavaScript runtime for YouTube
COPY --from=web /usr/local/bin/node /usr/local/bin/node
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU build of PyTorch by default. For NVIDIA: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch torchaudio --index-url ${TORCH_INDEX}

COPY pyproject.toml ./
COPY asciivid ./asciivid
RUN pip install -e ".[ml,llm]"
COPY assets ./assets
COPY styles ./styles
COPY objects ./objects
COPY templates ./templates
COPY config.yaml ./
COPY --from=web /app/frontend/dist ./frontend/dist

EXPOSE 8000
CMD ["asciivid", "api", "--host", "0.0.0.0"]
