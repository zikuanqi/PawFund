FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PAWFUND_HOST=0.0.0.0 \
    PAWFUND_PORT=7860 \
    PAWFUND_DB=/data/pawfund.db \
    PAWFUND_UPLOADS=/data/uploads \
    PAWFUND_USE_WAITRESS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libglib2.0-0 libjpeg62-turbo libpng16-16 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.5.1 torchvision==0.20.1 \
    && pip install --no-cache-dir -r requirements-app.txt

COPY . .
RUN mkdir -p /data/uploads && useradd --create-home --shell /bin/bash pawfund \
    && chown -R pawfund:pawfund /app /data
USER pawfund

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7860/healthz || exit 1

CMD ["python", "app/app.py"]
