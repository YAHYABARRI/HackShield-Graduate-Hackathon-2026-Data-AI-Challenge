FROM ghcr.io/astral-sh/uv:0.11 AS uv
FROM python:3.11-slim-bookworm

COPY --from=uv /uv /uvx /bin/
WORKDIR /app

ENV UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
ARG VERICLAIM_FEATURES=base
RUN if [ "$VERICLAIM_FEATURES" = vision ] || [ "$VERICLAIM_FEATURES" = ocr ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*; \
    fi
COPY .python-version pyproject.toml uv.lock ./
RUN case "$VERICLAIM_FEATURES" in \
      base) uv sync --locked --no-dev --extra ui ;; \
      vision) uv sync --locked --no-dev --extra ui --extra vision ;; \
      ocr) uv sync --locked --no-dev --extra ui --extra ocr ;; \
      rag) uv sync --locked --no-dev --extra ui --extra rag ;; \
      *) exit 2 ;; \
    esac

COPY vericlaim vericlaim
COPY frontend frontend
COPY .streamlit .streamlit
COPY configs configs
COPY contracts contracts
COPY data/sample-claim data/sample-claim
COPY data/synthetic-dataset data/synthetic-dataset
COPY results results

RUN useradd --create-home --uid 10001 app && mkdir runtime && chown app:app runtime
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "vericlaim.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
