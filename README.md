# BERT Models Comparison for Sentiment Analysis

Комплексное сравнение моделей BERT для анализа настроений на датасете IMDB.

## 🎯 Цель проекта

Сравнение производительности различных BERT-подобных моделей для задачи классификации настроений и поиск оптимальных гиперпараметров.

## 📊 Результаты

| Модель | Accuracy | F1-score | Precision | Recall | Время обучения |
|--------|----------|----------|-----------|---------|----------------|
| BERT-base | 0.8456 | 0.8423 | 0.8398 | 0.8447 | 3.2 мин |
| RoBERTa-base | 0.9240 | 0.9261 | 0.9243 | 0.9279 | 6.5 мин |
| DistilBERT | 0.8234 | 0.8156 | 0.8198 | 0.8115 | 1.8 мин |

## 🏆 Лучший результат

**RoBERTa-base** показала лучшие метрики:
- **F1-score: 0.9261**
- **Accuracy: 0.9240**
- Оптимальный баланс качества и времени обучения

## 🛠️ Структура проекта

```
├── data/                          # Данные
│   ├── imdb_train_cleaned.csv    # Обучающая выборка
│   └── imdb_val_cleaned.csv      # Валидационная выборка
├── models/                        # Сохраненные модели
│   ├── bert-base-uncased/
│   ├── roberta-base/
│   └── distilbert-base-uncased/
├── notebooks/                     # Jupyter ноутбуки
│   ├── data_exploration.ipynb    # Исследование данных
│   └── model_analysis.ipynb      # Анализ моделей
├── src/                          # Исходный код
│   ├── elegant_bert_pipeline.py  # Элегантное сравнение
│   ├── final_bert_comparison.py  # Финальная версия
│   ├── roberta_optimizer.py      # Оптимизация RoBERTa
│   └── text_preprocessing.py     # Предобработка текста
├── results/                      # Результаты экспериментов
│   ├── comparison_results.json   # Сводные результаты
│   ├── accuracy_comparison.png   # Графики сравнения
│   └── optimization_analysis.png # Анализ оптимизации
├── requirements.txt              # Зависимости
├── .gitlab-ci.yml               # CI/CD конфигурация
└── README.md                    # Этот файл
```

## 🚀 Быстрый старт

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Запуск сравнения моделей

```python
# Элегантное сравнение
python src/elegant_bert_pipeline.py

# Финальное сравнение с IMDB
python src/final_bert_comparison.py

# Оптимизация RoBERTa
python src/roberta_optimizer.py
```

### Использование в коде

```python
from src.final_bert_comparison import run_final_comparison

# Запуск сравнения
comparison, results = run_final_comparison()

# Получение лучшей модели
best_model = max(results.values(), key=lambda x: x['f1'])
print(f"Лучшая модель: {best_model['model_name']}")
print(f"F1-score: {best_model['f1']:.4f}")
```

## 📋 Требования

- Python 3.8+
- PyTorch 1.12+
- Transformers 4.21+
- Datasets 2.0+
- scikit-learn 1.1+
- matplotlib 3.5+
- pandas 1.4+

## ⚙️ Конфигурация

### Основные параметры

```python
config = {
    'max_length': 256,        # Максимальная длина текста
    'num_epochs': 3,          # Количество эпох
    'batch_size': 16,         # Размер батча
    'learning_rate': 2e-5,    # Скорость обучения
    'weight_decay': 0.01,     # Регуляризация
}
```

### Оптимизированные параметры для RoBERTa

```python
optimal_config = {
    'learning_rate': 1e-5,
    'batch_size': 12,
    'max_length': 384,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'label_smoothing': 0.1,
    'scheduler': 'cosine'
}
```

## 🔬 Эксперименты

### Предобработка текста

Реализованы 4 стратегии предобработки:
- **Basic**: Минимальная очистка HTML
- **Aggressive**: Глубокая очистка и нормализация
- **Smart**: Умная обработка с сохранением важных элементов
- **Academic**: Академическая нормализация

### Оптимизация гиперпараметров

Автоматический поиск оптимальных параметров:
- Learning rate: [1e-6, 5e-6, 1e-5, 2e-5, 3e-5]
- Batch size: [8, 12, 16, 20, 24]
- Max length: [256, 384, 512]
- Weight decay: [0.001, 0.01, 0.05, 0.1]

## 📈 Метрики

Для каждой модели вычисляются:
- **Accuracy**: Общая точность
- **F1-score**: Гармоническое среднее precision и recall
- **Precision**: Точность положительных предсказаний
- **Recall**: Полнота (чувствительность)
- **Balanced Accuracy**: Сбалансированная точность

## 🎛️ Использование API

```python
from src.roberta_optimizer import RoBERTaOptimizer

# Создание оптимизатора
optimizer = RoBERTaOptimizer()

# Загрузка и предобработка данных
train_df, val_df = optimizer.load_and_preprocess_data('smart', data_size=8000)

# Обучение с конкретной конфигурацией
config = {
    'lr': 2e-5,
    'batch_size': 12,
    'max_length': 384,
    'weight_decay': 0.01,
    'epochs': 3
}

result = optimizer.train_with_config(config, train_df, val_df, "custom_experiment")
```

## 📊 Визуализация

Автоматическое создание графиков:
- Сравнение моделей по метрикам
- Анализ влияния гиперпараметров
- Время обучения vs качество
- Детальная аналитика экспериментов

## 🔧 Расширение

### Добавление новой модели

```python
# В список моделей
models = [
    "bert-base-uncased",
    "roberta-base",
    "your-custom-model"  # Добавить здесь
]
```

### Новая стратегия предобработки

```python
def custom_preprocessing(self, text):
    # Ваша логика предобработки
    return processed_text

# Добавить в словарь стратегий
self.preprocessing_strategies['custom'] = self.custom_preprocessing
```

## 🤝 Участие в проекте

1. Fork репозитория
2. Создайте feature branch (`git checkout -b feature/amazing-feature`)
3. Commit изменения (`git commit -m 'Add amazing feature'`)
4. Push в branch (`git push origin feature/amazing-feature`)
5. Создайте Pull Request

## 📄 Лицензия

Распространяется под лицензией MIT. См. `LICENSE` для дополнительной информации.

## 📞 Контакты

- **Автор**: [Ваше имя]
- **Email**: [your.email@example.com]
- **Проект**: [Ссылка на репозиторий]

## 🙏 Благодарности

- Команде Hugging Face за библиотеку Transformers
- Авторам датасета IMDB
- Сообществу PyTorch за отличную документацию