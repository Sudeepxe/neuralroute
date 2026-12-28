FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/app/.venv/bin:$PATH

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Exactly the versions in uv.lock. uv itself is not kept in the image.
RUN pip install --quiet uv \
    && uv sync --locked --no-dev --no-editable --no-cache \
    && pip uninstall --quiet --yes uv

COPY configs ./configs

RUN useradd --create-home --uid 1000 neuralroute \
    && mkdir -p evidence experiments datasets \
    && chown -R neuralroute:neuralroute evidence experiments datasets
USER neuralroute

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "neuralroute.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
