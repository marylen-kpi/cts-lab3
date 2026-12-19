FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN mkdir -p /data

EXPOSE 8000 8001
CMD ["uvicorn", "--factory", "app.coordinator:create_coordinator_app", "--host", "0.0.0.0", "--port", "8000"]