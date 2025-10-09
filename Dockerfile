FROM python:3.11-slim

WORKDIR /app

# 1. Copy only the requirements file first to leverage Docker's layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Copy the service account key required for authentication
COPY service-account-key.json .

# 3. Copy the application source code and necessary assets
COPY app.py .
COPY routes.py .
COPY services.py .
COPY rag.py .
COPY vlm.py .
COPY ingest.py .
COPY --chown=app:app thumbnails ./thumbnails

# Set an environment variable that Google Cloud SDKs automatically look for
ENV GOOGLE_APPLICATION_CREDENTIALS="/app/service-account-key.json"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Run the app with gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--timeout", "120", "app:app"]
