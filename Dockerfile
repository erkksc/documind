FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 documind
USER documind
EXPOSE 8000
CMD ["uvicorn", "documind.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
