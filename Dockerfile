FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    CHROMA_PATH=/app/chroma_psych_db \
    DATA_DIR=/app/data \
    PORT=7860

WORKDIR /app

# Run as a non-root user. /app/data is the directory the SQLite database lives in;
# docker-compose mounts a volume there so user data survives restarts.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data \
    && chown appuser:appuser /app/data

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=appuser:appuser chroma_psych_db ./chroma_psych_db
COPY agent_core.py app.py db.py healthcheck.py ./
COPY static ./static

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=8s --start-period=20s --retries=3 \
    CMD ["python", "healthcheck.py"]

# Shell form so ${PORT} is expanded: hosts such as Render and Railway assign the port at runtime.
# --proxy-headers and --forwarded-allow-ips make rate limits and cookies use the real client
# and HTTPS scheme behind the host's proxy. Set FORWARDED_ALLOW_IPS to your proxy's address if you know it.
CMD exec uvicorn app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips "${FORWARDED_ALLOW_IPS:-*}"
