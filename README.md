---
title: АнтиФрод-ассистент
emoji: 🛡️
colorFrom: red
colorTo: yellow
sdk: static
pinned: false
---

# АнтиФрод-ассистент

ИИ-помощник для распознавания мошеннических SMS и сообщений в мессенджерах.
Команда «Интеллектуальный вектор», группа АЖиОЗ 25-26.

- `index.html` — интерфейс.
- `antifraud.js` — работа модели ИИ в браузере.
- `model.json` — веса модели: TF-IDF + логистическая регрессия, обучена в Python (scikit-learn).
- `dataset.csv` — датасет (840 сообщений), `test_messages.csv` — 30 сообщений для проверки точности.
- `make_dataset.py`, `train.py`, `export_model.py` — создание датасета, обучение и проверка модели, экспорт весов в model.json.
