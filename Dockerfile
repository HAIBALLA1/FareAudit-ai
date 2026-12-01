FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LANGSMITH_TRACING=false

WORKDIR /app

COPY requirements.txt .
# The reference embedding model runs on CPU.
RUN python -m pip install --no-cache-dir --no-compile --index-url https://download.pytorch.org/whl/cpu "torch==$(sed -n 's/^torch==//p' requirements.txt)" \
    && python -m pip install --no-cache-dir --no-compile -r requirements.txt \
    && python -m pip check

RUN groupadd --gid 10001 fareaudit \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin fareaudit \
    && mkdir -p /app/models "${HF_HOME}" \
    && chown -R fareaudit:fareaudit /app/models /app/.cache

COPY main.py .
COPY src/ src/
COPY knowledge/ knowledge/
COPY --chown=fareaudit:fareaudit chroma_db/ chroma_db/

USER fareaudit
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
