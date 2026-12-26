import requests
import json
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"

recognized_text = "Нафиксируй простой токарного станка №5. Причина не справность двигателя."

# Время записи аудио — подставляем как start_time по умолчанию
now = datetime.now()
record_time = now.strftime("%H:%M")
record_date = now.strftime("%d.%m.%Y")

prompt = f"""Ты агент производственного предприятия.
Извлеки данные из сообщения сотрудника в JSON.

СТРОГО ОГРАНИЧЕНИЯ:
- document_type может быть ТОЛЬКО: "downtime" (простой), "production" (выпуск), "quality" (брак).
- Если тип неясен — ставь "downtime".
- НЕ придумывай номера оборудования и причины. Если данных нет — null.
- Исправляй очевидные опечатки распознавания речи (например, "не справность" → "неисправность").

ВРЕМЯ СОБЫТИЯ:
- Сообщение записано {record_date} в {record_time}.
- Если сотрудник НЕ назвал время начала — используй start_time = "{record_time}".
- Если сотрудник НЕ назвал дату — используй date = "{record_date}".
- end_time и duration всегда null, если сотрудник их не назвал явно.

ПОЛЯ JSON (все значения — строки или null, НИКАКИХ списков):
- document_type: строка
- equipment: строка или null
- reason: строка или null
- date: строка "ДД.ММ.ГГГГ" или null
- start_time: строка "ЧЧ:ММ" или null
- end_time: строка "ЧЧ:ММ" или null
- duration: строка или null
- missing_fields: строка — недостающие поля через запятую, НА РУССКОМ. Если всё заполнено — пустая строка "".

Сообщение сотрудника: {recognized_text}

Ответь ТОЛЬКО валидным JSON, без пояснений."""

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": prompt}],
    "stream": False,
    "format": "json"
}

print("Отправляю текст в Qwen...")
resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
resp.raise_for_status()

answer = resp.json()["message"]["content"]
print("\n=== Ответ Qwen ===")
print(answer)

data = json.loads(answer)
print("\n=== Разбор ===")
print(f"Тип:        {data.get('document_type')}")
print(f"Оборудование: {data.get('equipment')}")
print(f"Причина:    {data.get('reason')}")
print(f"Дата:       {data.get('date')}")
print(f"Начало:     {data.get('start_time')}")
print(f"Конец:      {data.get('end_time')}")
print(f"Недостаёт:  {data.get('missing_fields')}")