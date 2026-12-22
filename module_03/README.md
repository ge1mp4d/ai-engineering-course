# M3. Подготовка данных и запуск

В папке module_03 используйте отдельное окружение Python 3.11. Скачайте оригинальный module_03.zip в папку загрузок из занятия 5. Полные документы курса в публичную ветку не включены.

```powershell
python -m pip install -r requirements.txt
python prepare_data.py "$HOME/Downloads/module_03.zip"
python -m unittest -v test_module
python ingestion.py --embedded
python vector_store.py --embedded
```

Команда prepare_data извлекает только данные. Существующие файлы сохраняются. При первом запуске нужен доступ к весам модели. Для проверки использована CPU-сборка torch и локальная база Qdrant.

## Дополнительные проверки

- python parse_documents.py обрабатывает PDF и загружает недостающий ГОСТ.
- python generate_corpus.py --rebuild пересобирает синтетические документы из сохранённых данных без вызовов к модели.
- python embeddings_demo.py сравнивает модели.
- python compare_chunks.py сравнивает три варианта нарезки без замены рабочего индекса.

Перед повторными экспериментами сохраните копию исходного корпуса. Запуск generate_corpus.py без --rebuild обращается к GigaChat и расходует токены.
