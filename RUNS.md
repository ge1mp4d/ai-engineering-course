# M6. Результаты запусков

[Описание и выводы](module_06/REFLECTION.md)

Выдержки из журналов PowerShell. Python 3.11.18. Время и расход относятся к конкретным запускам.

### Автономные тесты

```text
Ran 1 test in 2.790s
OK
```

### Сводка аудита

```text
1) Сколько всего записей с ok=false?  (ответ: 5)
  2) Сколько вызовов create_incident?    (ответ: 4)
  3) Отказов create с role=viewer?        (ответ: 1)
  4) Отказов с priority «urgent»?         (ответ: 1)
```
### Проверка роли

```text
Запись отклонена. Роль admin недоступна в сессии инженера.
```
### Проверка двух операций в отдельном хранилище

```text
call_tool(get_equipment_status, {"equipment_id": "PUMP-07"})
      "ok": true,
  call_tool(create_incident, {"description": "вибрация", "equipment_id": "SEP-04", "priority": "high", "role": "engineer"})
      "ok": true,
```
