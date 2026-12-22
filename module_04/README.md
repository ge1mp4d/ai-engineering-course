# M4. Подготовка данных и запуск

В папке module_04 используйте отдельное окружение Python 3.11. Скачайте оригинальный module_04.zip в папку загрузок из занятия 7. Полные документы курса в публичную ветку не включены.

```powershell
python -m pip install -r requirements.txt
python prepare_data.py "$HOME/Downloads/module_04.zip"
python -m unittest -v test_module
python ingestion.py --embedded
python vector_store.py --embedded
```

Команда prepare_data извлекает только данные. Существующие файлы сохраняются. При первом запуске нужен доступ к весам модели. Для проверки использована CPU-сборка torch и локальная база Qdrant.

## Генерация

Для rag_assistant.py --embedded и evaluate_rag.py --embedded нужен GIGACHAT_CREDENTIALS. Опция --sweep многократно перестраивает индекс и вызывает модель, поэтому перед запуском проверьте лимиты. Базовые тесты используют локальные данные без отправки запросов провайдеру.
