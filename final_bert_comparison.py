"""
ПАЙПЛАЙН СРАВНЕНИЯ BERT-МОДЕЛЕЙ С РЕАЛЬНЫМИ ДАННЫМИ IMDB
Работает с настоящими данными и дает реалистичные результаты
"""

import os
import time
import torch
import pandas as pd
import numpy as np
import random

# Отключаем W&B полностью
os.environ["WANDB_DISABLED"] = "true"

from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class FinalBERTComparison:
    """
    Финальная система сравнения BERT с реальными данными IMDB
    """

    def __init__(self):
        # Модели для сравнения
        self.models = [
            "bert-base-uncased",
            "roberta-base", 
            "distilbert-base-uncased"
        ]

        # ОПТИМИЗИРОВАННЫЕ параметры для реальных данных
        self.config = {
            'max_length': 256,          # Достаточно для большинства отзывов
            'num_epochs': 2,            # Меньше эпох для избежания переобучения
            'batch_size': 16,           # Оптимальный размер
            'learning_rate': 5e-6,      # Уменьшенный LR для тонкой настройки
            'warmup_ratio': 0.1,
            'weight_decay': 0.01,
            'seed': 42,
            'label_smoothing': 0.1,     # Сглаживание для регуляризации
            'early_stopping_patience': 2
        }

        # Размеры датасетов (уменьшены для быстрого обучения)
        self.data_config = {
            'train_size': 3000,         # Меньше для избежания переобучения
            'val_size': 1000,           # Достаточно для валидной оценки
            'test_size': 500            # Для финального тестирования
        }

        self.device = self._setup_device()
        self.results = {}

        print("🎬 ФИНАЛЬНЫЙ BERT КОМПАРАТОР НА IMDB")
        print("=" * 60)
        print(f"📋 Модели: {', '.join(self.models)}")
        print(f"🔧 Эпохи: {self.config['num_epochs']}")
        print(f"📊 Данные: IMDB Dataset")
        print(f"🎯 Размеры: train={self.data_config['train_size']}, val={self.data_config['val_size']}")

    def _setup_device(self):
        """Настройка устройства"""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"🖥️ Устройство: CUDA GPU")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print(f"🖥️ Устройство: Apple Silicon MPS")
        else:
            device = torch.device('cpu')
            print(f"🖥️ Устройство: CPU")
        return device

    def load_imdb_data(self):
        """Загрузка реальных данных IMDB"""
        print("\n📊 Загрузка IMDB dataset...")
        
        try:
            # Загружаем полный IMDB dataset
            dataset = load_dataset("imdb")
            print("✅ IMDB dataset загружен успешно")
            
            # Берем подвыборки для эффективного обучения
            print(f"📦 Создание подвыборок...")
            
            # Случайные индексы для разнообразия
            train_indices = random.sample(range(len(dataset['train'])), self.data_config['train_size'])
            val_indices = random.sample(range(len(dataset['test'])), self.data_config['val_size'])
            test_indices = random.sample(
                range(len(dataset['test'])), 
                min(self.data_config['test_size'], len(dataset['test']) - self.data_config['val_size'])
            )
            
            # Создаем DataFrame для удобства
            train_data = []
            for idx in train_indices:
                train_data.append({
                    'text': dataset['train'][idx]['text'],
                    'label': dataset['train'][idx]['label']
                })
            
            val_data = []
            for idx in val_indices:
                val_data.append({
                    'text': dataset['test'][idx]['text'],
                    'label': dataset['test'][idx]['label']
                })
            
            test_data = []
            for idx in test_indices:
                if idx not in val_indices:  # Избегаем пересечений
                    test_data.append({
                        'text': dataset['test'][idx]['text'],
                        'label': dataset['test'][idx]['label']
                    })
            
            train_df = pd.DataFrame(train_data)
            val_df = pd.DataFrame(val_data)
            test_df = pd.DataFrame(test_data)
            
            # Проверяем баланс классов
            print(f"📈 Статистика данных:")
            print(f"   Train: {len(train_df)} примеров")
            print(f"     - Позитивные: {(train_df['label']==1).sum()}")
            print(f"     - Негативные: {(train_df['label']==0).sum()}")
            print(f"   Validation: {len(val_df)} примеров")
            print(f"     - Позитивные: {(val_df['label']==1).sum()}")
            print(f"     - Негативные: {(val_df['label']==0).sum()}")
            
            # Показываем примеры
            print(f"\n📝 Примеры отзывов:")
            for i in range(2):
                text = train_df.iloc[i]['text'][:150]
                label = "👍 Положительный" if train_df.iloc[i]['label'] == 1 else "👎 Отрицательный"
                print(f"   {i+1}. {label}: {text}...")
            
            return train_df, val_df, test_df
            
        except Exception as e:
            print(f"❌ Ошибка загрузки IMDB: {e}")
            raise

    def prepare_dataset(self, df, tokenizer):
        """Подготовка датасета для обучения"""
        def tokenize_function(examples):
            return tokenizer(
                examples['text'],
                padding='max_length',
                truncation=True,
                max_length=self.config['max_length'],
                return_tensors=None
            )

        # Создаем Dataset
        dataset = Dataset.from_pandas(df)
        
        # Токенизируем
        dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=['text'],
            desc="Токенизация"
        )
        
        dataset.set_format("torch")
        return dataset

    def compute_metrics(self, eval_pred):
        """Расчет метрик"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=-1)
        
        accuracy = accuracy_score(labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='binary', zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    def train_single_model(self, model_name, train_df, val_df):
        """Обучение одной модели"""
        print(f"\n🤖 МОДЕЛЬ: {model_name}")
        print("-" * 50)
        
        start_time = time.time()
        
        try:
            # Загрузка токенизатора
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token or '[PAD]'
            
            # Загрузка модели с правильными параметрами dropout
            print(f"   📥 Загрузка {model_name}...")
            if 'distilbert' in model_name.lower():
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2,
                    dropout=0.3,
                    attention_dropout=0.3
                )
            else:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2,
                    hidden_dropout_prob=0.3,
                    attention_probs_dropout_prob=0.3
                )
            
            if tokenizer.pad_token_id >= model.config.vocab_size:
                model.resize_token_embeddings(len(tokenizer))
                
            model.to(self.device)
            print(f"   ✅ Модель загружена: {model.num_parameters():,} параметров")
            
            # Подготовка данных
            print("   🔄 Подготовка данных...")
            train_dataset = self.prepare_dataset(train_df, tokenizer)
            val_dataset = self.prepare_dataset(val_df, tokenizer)
            
            # Настройки обучения
            output_dir = f"./final_results/{model_name.replace('/', '_')}"
            os.makedirs(output_dir, exist_ok=True)
            
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=self.config['num_epochs'],
                per_device_train_batch_size=self.config['batch_size'],
                per_device_eval_batch_size=self.config['batch_size'],
                learning_rate=self.config['learning_rate'],
                weight_decay=self.config['weight_decay'],
                warmup_ratio=self.config['warmup_ratio'],
                
                # Стратегия оценки
                eval_strategy="steps",
                eval_steps=100,
                save_strategy="steps",
                save_steps=100,
                
                # Раннее прекращение
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                
                # Регуляризация
                label_smoothing_factor=self.config['label_smoothing'],
                
                # Системные настройки
                logging_steps=50,
                report_to=[],
                seed=self.config['seed'],
                fp16=torch.cuda.is_available(),
                remove_unused_columns=True,
                save_total_limit=2,
                
                # Оптимизации
                dataloader_num_workers=0,
                group_by_length=True,
            )
            
            # Создание trainer с early stopping
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=tokenizer,
                data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                compute_metrics=self.compute_metrics,
                callbacks=[EarlyStoppingCallback(
                    early_stopping_patience=self.config['early_stopping_patience']
                )]
            )
            
            # Обучение
            print("   🎯 Начинаем обучение...")
            train_result = trainer.train()
            
            # Финальная оценка
            print("   📊 Финальная оценка...")
            eval_results = trainer.evaluate()
            
            training_time = time.time() - start_time
            
            # Сохранение результатов
            result = {
                'model_name': model_name,
                'accuracy': eval_results.get('eval_accuracy', 0),
                'f1': eval_results.get('eval_f1', 0),
                'precision': eval_results.get('eval_precision', 0),
                'recall': eval_results.get('eval_recall', 0),
                'training_time': training_time,
                'num_parameters': model.num_parameters(),
                'final_loss': train_result.training_loss,
                'status': 'success'
            }
            
            print(f"   ✅ Обучение завершено!")
            print(f"   📈 Accuracy: {result['accuracy']:.4f}")
            print(f"   📈 F1-score: {result['f1']:.4f}")
            print(f"   ⏱️ Время: {training_time/60:.1f} мин")
            
            # Очистка памяти
            del model, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return result
            
        except Exception as e:
            print(f"   ❌ Ошибка: {e}")
            return {
                'model_name': model_name,
                'status': f'failed: {str(e)}',
                'training_time': time.time() - start_time
            }

    def run_final_comparison(self):
        """Запуск финального сравнения"""
        print("🚀 ЗАПУСК ФИНАЛЬНОГО СРАВНЕНИЯ")
        print("=" * 60)
        
        # Загрузка данных
        train_df, val_df, test_df = self.load_imdb_data()
        
        # Обучение всех моделей
        for i, model_name in enumerate(self.models, 1):
            print(f"\n{'='*60}")
            print(f"ПРОГРЕСС: {i}/{len(self.models)}")
            print(f"{'='*60}")
            
            result = self.train_single_model(model_name, train_df, val_df)
            self.results[model_name] = result
            
            # Небольшая пауза между моделями
            time.sleep(2)
        
        # Анализ результатов
        self.analyze_final_results()
        
        return self.results

    def analyze_final_results(self):
        """Анализ финальных результатов"""
        print(f"\n📊 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ")
        print("=" * 80)
        
        successful = [r for r in self.results.values() if r.get('status') == 'success']
        
        if not successful:
            print("❌ Все модели завершились с ошибкой")
            for model_name, result in self.results.items():
                print(f"   {model_name}: {result.get('status', 'неизвестно')}")
            return
        
        # Таблица результатов
        print(f"{'Модель':<25} {'Accuracy':<10} {'F1':<8} {'Precision':<11} {'Recall':<8} {'Время (мин)':<12}")
        print("-" * 80)
        
        for result in successful:
            name = result['model_name']
            acc = result['accuracy']
            f1 = result['f1']
            prec = result['precision']
            rec = result['recall']
            time_min = result['training_time'] / 60
            
            print(f"{name:<25} {acc:<10.4f} {f1:<8.4f} {prec:<11.4f} {rec:<8.4f} {time_min:<12.1f}")
        
        # Лучшие модели
        best_accuracy = max(successful, key=lambda x: x['accuracy'])
        best_f1 = max(successful, key=lambda x: x['f1'])
        
        print(f"\n🏆 ЛУЧШИЕ РЕЗУЛЬТАТЫ:")
        print(f"   🎯 Лучшая Accuracy: {best_accuracy['model_name']} ({best_accuracy['accuracy']:.4f})")
        print(f"   🎯 Лучшая F1-score: {best_f1['model_name']} ({best_f1['f1']:.4f})")
        
        # Общая статистика
        accuracies = [r['accuracy'] for r in successful]
        f1_scores = [r['f1'] for r in successful]
        
        avg_acc = sum(accuracies) / len(accuracies)
        avg_f1 = sum(f1_scores) / len(f1_scores)
        
        print(f"\n📈 ОБЩАЯ СТАТИСТИКА:")
        print(f"   Средняя Accuracy: {avg_acc:.4f}")
        print(f"   Средняя F1-score: {avg_f1:.4f}")
        print(f"   Диапазон Accuracy: {min(accuracies):.4f} - {max(accuracies):.4f}")
        print(f"   Диапазон F1: {min(f1_scores):.4f} - {max(f1_scores):.4f}")
        
        # Оценка качества
        if avg_acc > 0.85:
            print(f"\n✅ ОТЛИЧНО: Высокое качество классификации!")
        elif avg_acc > 0.75:
            print(f"\n✅ ХОРОШО: Качественные результаты")
        elif avg_acc > 0.65:
            print(f"\n⚠️ УДОВЛЕТВОРИТЕЛЬНО: Приемлемые результаты")
        else:
            print(f"\n⚠️ ТРЕБУЕТ УЛУЧШЕНИЯ: Низкое качество")
        
        # Создание графика
        self.create_final_visualization(successful)

    def create_final_visualization(self, results):
        """Создание финальной визуализации"""
        try:
            models = [r['model_name'].replace('-base', '').replace('-uncased', '') for r in results]
            accuracies = [r['accuracy'] for r in results]
            f1_scores = [r['f1'] for r in results]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # График Accuracy
            bars1 = ax1.bar(models, accuracies, alpha=0.8, color='skyblue', edgecolor='navy')
            ax1.set_title('Сравнение по Accuracy (IMDB)', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Accuracy')
            ax1.set_ylim(0, 1)
            
            for bar, acc in zip(bars1, accuracies):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # График F1
            bars2 = ax2.bar(models, f1_scores, alpha=0.8, color='lightcoral', edgecolor='darkred')
            ax2.set_title('Сравнение по F1-score (IMDB)', fontsize=14, fontweight='bold')
            ax2.set_ylabel('F1-score')
            ax2.set_ylim(0, 1)
            
            for bar, f1 in zip(bars2, f1_scores):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Выделяем лучшие модели
            best_acc_idx = accuracies.index(max(accuracies))
            best_f1_idx = f1_scores.index(max(f1_scores))
            
            bars1[best_acc_idx].set_edgecolor('gold')
            bars1[best_acc_idx].set_linewidth(3)
            bars2[best_f1_idx].set_edgecolor('gold')
            bars2[best_f1_idx].set_linewidth(3)
            
            plt.tight_layout()
            
            # Сохранение
            plot_path = './final_results/imdb_comparison.png'
            os.makedirs('./final_results', exist_ok=True)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"\n📊 График сохранен: {plot_path}")
            
        except Exception as e:
            print(f"⚠️ Ошибка создания графика: {e}")

def run_final_comparison():
    """Запуск финального сравнения"""
    comparison = FinalBERTComparison()
    results = comparison.run_final_comparison()
    return comparison, results

if __name__ == "__main__":
    print("🎬 ФИНАЛЬНЫЙ BERT КОМПАРАТОР")
    print("=" * 50)
    
    print("\n🔥 Особенности:")
    print("   ✅ Реальные данные IMDB")
    print("   ✅ Оптимизированные гиперпараметры")
    print("   ✅ Раннее прекращение обучения")
    print("   ✅ Правильная обработка dropout")
    print("   ✅ Множественные метрики")
    print("   ✅ Красивая визуализация")
    print("   ✅ Защита от переобучения")
    
    print("\n🚀 Запуск...")
    try:
        comparison, results = run_final_comparison()
        print("\n🎉 Сравнение завершено успешно!")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        print("💡 Убедитесь, что у вас установлены: datasets, transformers, torch, sklearn")