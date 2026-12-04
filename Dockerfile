FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY herbagent ./herbagent
COPY frontend ./frontend
COPY data ./data
COPY experiments/results ./experiments/results
COPY run_server.py ./

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["herbagent", "serve", "--host", "0.0.0.0", "--port", "8000", "--no-browser"]
