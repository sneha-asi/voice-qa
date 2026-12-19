FROM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
ENV VITE_LOCAL_DEMO=true
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src QA_WEB_ROOT=/app/web
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home qa && mkdir /app/data && chown qa:qa /app/data
COPY backend/pyproject.toml ./
COPY backend/src/api ./src/api
RUN python -m pip install --no-cache-dir .
COPY backend/alembic.ini ./
COPY backend/alembic ./alembic
COPY --from=frontend /ui/dist ./web
USER qa
EXPOSE 8001
CMD ["sh","-c","python -m alembic upgrade head && exec python -m uvicorn api.main:app --no-access-log --host 0.0.0.0 --port 8001"]
