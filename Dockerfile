# Topic 10: Deployment
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Dependencies first so this layer caches across code edits.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Only what the server needs at runtime. eval/ and optimize/ are dev tooling
# and are intentionally left out of the image.
COPY main.py .
COPY issue_classifier/ ./issue_classifier/

# Run as non-root.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# GROQ_API_KEY and GITHUB_TOKEN must be supplied at run time, e.g.
#   docker run --rm -p 8080:8080 --env-file .env adk-triage
# Never bake secrets into the image with COPY .env or ENV.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
