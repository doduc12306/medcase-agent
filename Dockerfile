FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_NAME="<Name>" \
    RUNTIME_MODE=mock \
    LOW_VRAM_MODE=true \
    PORT=7860

WORKDIR /app

# Traditional Chinese (HK) CJK font for Patient Summary PDF export
RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY backend ./backend
COPY data ./data
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && if [ ! -f data/cases/CASE-001/metadata.json ]; then python scripts/prepare_golden_cases.py; fi

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
