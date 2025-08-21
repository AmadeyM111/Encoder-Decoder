# Используем официальный Python образ
FROM python:3.9-slim

# Метаданные
LABEL maintainer="BERT Comparison Project"
LABEL description="Docker image for BERT models comparison and optimization"
LABEL version="1.0"

# Устанавливаем системные зависимости
RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Создаем рабочую директорию
WORKDIR /app

# Копируем файл зависимостей
COPY requirements.txt .

# Обновляем pip и устанавливаем Python зависимости
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Копируем исходный код
COPY . .

# Создаем необходимые директории
RUN mkdir -p /app/data \
    /app/models \
    /app/results \
    /app/experiments \
    /app/logs

# Устанавливаем переменные окружения
ENV PYTHONPATH=/app
ENV TRANSFORMERS_CACHE=/app/models/.cache
ENV HF_HOME=/app/models/.cache
ENV WANDB_DISABLED=true

# Создаем пользователя для безопасности
RUN useradd --create-home --shell /bin/bash app && \
    chown -R app:app /app
USER app

# Порт для Jupyter (если нужен)
EXPOSE 8888

# Команда по умолчанию
CMD ["python", "-c", "print('🤖 BERT Comparison Container готов!'); print('Доступные скрипты:'); print('- python elegant_bert_pipeline.py'); print('- python final_bert_comparison.py'); print('- python roberta_optimizer.py'); exec('/bin/bash')"]

# Альтернативные точки входа
# Для запуска элегантного сравнения:
# docker run --rm -it bert-comparison python elegant_bert_pipeline.py

# Для запуска финального сравнения:
# docker run --rm -it bert-comparison python final_bert_comparison.py

# Для оптимизации RoBERTa:
# docker run --rm -it bert-comparison python roberta_optimizer.py

# Для интерактивной работы:
# docker run --rm -it bert-comparison bash

# Для Jupyter:
# docker run --rm -p 8888:8888 -it bert-comparison jupyter notebook --ip=0.0.0.0 --no-browser --allow-root