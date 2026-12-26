# storage/txt_writer.py
import os
from datetime import datetime

# === МАППИНГ СОСТОЯНИЙ: код -> читаемое название ===
STATE_LABELS = {
    "downtime": "Простой",
    "launch": "Эксплуатация",      # <-- здесь меняем отображение launch
    "running": "В работе",
    "test": "Тестовый режим",
    "maintenance": "Обслуживание",
}

TEMPLATES = {
    "state": """РЕГИСТРАЦИЯ СОСТОЯНИЯ ОБОРУДОВАНИЯ
Дата события: {date}
Время: {time}
Оборудование: {equipment}
Состояние: {state_type}
{reason_block}
Оператор: {operator}
Статус: Зарегистрировано
Источник: Голосовое сообщение
""",
    "defect": """РЕГИСТРАЦИЯ ДЕФЕКТА ОБОРУДОВАНИЯ
Дата события: {date}
Время: {time}
Оборудование: {equipment}
Узел/деталь: {node}
Описание дефекта:
{defect_description}
Оператор: {operator}
Статус: Зарегистрировано
Источник: Голосовое сообщение
"""
}


def _clean_data(data: dict) -> dict:
    """Заменить None на '—' для красивого отображения."""
    return {k: ("—" if v is None else v) for k, v in data.items()}


def _format_state_template(data: dict) -> str:
    """Форматирование шаблона состояния с подстановкой читаемого названия."""
    cleaned = _clean_data(data)

    # Преобразуем код состояния в читаемое название
    raw_state = cleaned.get("state_type", "")
    cleaned["state_type"] = STATE_LABELS.get(raw_state, raw_state)

    # Формируем блок причины (только для простоя)
    reason_block = ""
    if raw_state == "downtime":
        reason = cleaned.get("reason")
        if reason and reason != "—":
            reason_block = f"Причина простоя: {reason}"
        else:
            reason_block = "Причина простоя: — (не указана)"

    cleaned["reason_block"] = reason_block

    return TEMPLATES["state"].format(**cleaned)


def save_document(doc_type: str, data: dict, output_dir: str = "output") -> str:
    """Сохранить документ в TXT."""
    if doc_type not in TEMPLATES:
        raise ValueError(f"Неизвестный тип документа: {doc_type}")

    doc_dir = os.path.join(output_dir, doc_type)
    os.makedirs(doc_dir, exist_ok=True)

    now = datetime.now()
    filename = f"{doc_type}_{now.strftime('%Y-%m-%d_%H%M%S')}.txt"
    filepath = os.path.join(doc_dir, filename)

    if doc_type == "state":
        content = _format_state_template(data)
    else:
        content = TEMPLATES[doc_type].format(**_clean_data(data))

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return filepath


def preview_document(doc_type: str, data: dict) -> str:
    """Показать документ без сохранения."""
    if doc_type not in TEMPLATES:
        return f"Неизвестный тип: {doc_type}"

    if doc_type == "state":
        return _format_state_template(data)
    else:
        return TEMPLATES[doc_type].format(**_clean_data(data))