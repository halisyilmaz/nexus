# ---------- builder: install runtime Python deps only ----------
FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --root-user-action=ignore \
    --prefix=/install -r requirements.txt

# ---------- final: lean runtime image (no torch, no optimum) ----------
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /install /usr/local

# Models are mounted at runtime via docker-compose volume (./ai-engine/models -> /app/models).
# Run scripts/build-and-ship.ps1 to build & SCP models to the host before first deploy.
RUN mkdir -p /app/models

RUN groupadd -g 1000 oasis && useradd -u 1000 -g oasis -s /bin/sh oasis \
    && mkdir -p /app/config/taxonomy && chown -R 1000:1000 /app

COPY --chown=1000:1000 app/ /app/app/

USER 1000:1000

EXPOSE 8100

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100", "--no-access-log"]
