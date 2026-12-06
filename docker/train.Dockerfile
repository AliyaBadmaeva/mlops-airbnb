# Образ для batch-обучения: читает данные из S3, обучает Pipeline, кладёт model.pkl в volume и завершается.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/artifacts \
    MODEL_PATH=/artifacts/model.pkl

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Ключи S3 сюда НЕ попадают: они приходят при запуске из .env (см. compose.yaml).
CMD ["python", "-m", "src.train", "--output-dir", "/artifacts"]
