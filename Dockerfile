# Deployment image. For local development run the service directly (see README).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 LIVENESS_PROJECT_ROOT=/srv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .
COPY configs ./configs
COPY models ./models
COPY web ./web
# CI runs `liveness models fetch` before the build; this fails the build on a missing or tampered model.
RUN liveness models verify
RUN useradd --uid 10001 --no-create-home app && mkdir -p artifacts captures && chown -R app artifacts captures
USER app
EXPOSE 8000
CMD ["liveness", "serve", "--host", "0.0.0.0", "--port", "8000"]
