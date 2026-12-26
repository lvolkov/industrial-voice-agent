# config/equipment_dict.py
import os
import re
from datetime import datetime

# Импорты справочников (только данные)
from config.equipment_catalog import EQUIPMENT_ALIASES
from config.reasons_catalog import REASONS_ALIASES, STATES_ALIASES
from config.nodes_catalog import NODES_ALIASES
from config.word_corrections import apply_word_corrections

LOG_FILE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "logs", "unrecognized.log")
)

# Объединяем все справочники для нормализации текста
ALL_ALIASES = {**EQUIPMENT_ALIASES, **REASONS_ALIASES, **NODES_ALIASES}

# Ключевые слова для определения типа документа
DEFECT_KEYWORDS = ["поломка", "дефект", "трещина", "износ", "сломался", "неисправность"]
STATE_KEYWORDS_DOWNTIME = STATES_ALIASES["downtime"]
STATE_KEYWORDS_LAUNCH = STATES_ALIASES["launch"]


def normalize_text(text: str) -> str:
    """Исправить частые искажения Whisper по справочнику."""
    # 1. Сначала правим отдельные искажённые слова
    result = apply_word_corrections(text)
    
    # 2. Потом заменяем фразы по основному справочнику
    variants = [(v, c) for c, vs in ALL_ALIASES.items() for v in vs]
    variants.sort(key=lambda x: len(x[0]), reverse=True)
    for variant, canonical in variants:
        pattern = r'\b' + re.escape(variant) + r'\b'
        result = re.sub(pattern, canonical, result, flags=re.IGNORECASE)
    
    return result


def log_recognition(raw_text: str, normalized_text: str):
    """Записать в лог."""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    changed = "✓ ИСПРАВЛЕНО" if raw_text != normalized_text else "— без изменений"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {changed}\n  RAW: {raw_text}\n  NORM: {normalized_text}\n\n")


def find_suspicious_words(text: str) -> list:
    """Найти подозрительные слова (не из справочника)."""
    known = set()
    for c, vs in ALL_ALIASES.items():
        for w in c.split():
            known.add(w.lower())
        for v in vs:
            for w in v.split():
                known.add(w.lower())
    
    words = re.findall(r'[а-яёА-ЯЁ]+', text)
    suspicious = []
    for w in words:
        wl = w.lower()
        if len(wl) >= 4 and wl not in known:
            suspicious.append(w)
    return list(dict.fromkeys(suspicious))


def detect_document_type(text: str) -> str:
    """Определить тип документа по ключевым словам."""
    text_lower = text.lower()
    
    for keyword in DEFECT_KEYWORDS:
        if keyword in text_lower:
            return "defect"
    
    for keyword in STATE_KEYWORDS_DOWNTIME:
        if keyword in text_lower:
            return "state"
    for keyword in STATE_KEYWORDS_LAUNCH:
        if keyword in text_lower:
            return "state"
    
    return "state"


# === НОРМАЛИЗАЦИЯ КОДОВ (не доверяем LLM) ===
STATE_TYPE_MAP = {
    "downtime": "downtime", "простой": "downtime", "проcтой": "downtime",
    "остановка": "downtime", "остановилась": "downtime", "не работает": "downtime",
    "встала": "downtime", "стоит": "downtime",
    
    "launch": "launch", "запуск": "launch", "включили": "launch",
    "заработал": "launch", "запустили": "launch", "начала работать": "launch",
    
    "running": "running", "работает": "running", "в работе": "running",
    "эксплуатация": "running", "функционирует": "running", "штатный режим": "running",
    
    "test": "test", "тест": "test", "тестирование": "test",
    "тестовый режим": "test", "проверка": "test", "обкатка": "test",
    
    "maintenance": "maintenance", "обслуживание": "maintenance",
    "техобслуживание": "maintenance", "то": "maintenance",
    "плановое обслуживание": "maintenance", "профилактика": "maintenance",
}


def normalize_state_type(value) -> str | None:
    if not value or not isinstance(value, str):
        return None
    v = value.strip().lower()
    return STATE_TYPE_MAP.get(v)


def normalize_doc_type(value) -> str | None:
    if not value or not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v in ("state", "состояние", "downtime", "launch", "простой", "запуск"):
        return "state"
    if v in ("defect", "дефект", "поломка", "брак"):
        return "defect"
    return None


def sanitize_qwen_output(data: dict, context_text: str = "") -> dict:
    """Привести ответ Qwen к каноническим кодам до валидации."""
    from config.reasons_catalog import find_canonical_reason
    from config.nodes_catalog import find_canonical_node

    # 1. Тип документа
    dt = normalize_doc_type(data.get("document_type"))
    if not dt and context_text:
        dt = detect_document_type(context_text)
    data["document_type"] = dt or "state"

    # 2. Тип состояния
    if data["document_type"] == "state":
        st = normalize_state_type(data.get("state_type"))
        if not st and context_text:
            t = context_text.lower()
            if any(k in t for k in STATE_KEYWORDS_DOWNTIME):
                st = "downtime"
            elif any(k in t for k in STATE_KEYWORDS_LAUNCH):
                st = "launch"
        data["state_type"] = st

    # 3. Оборудование — нормализация фразы
    if data.get("equipment"):
        data["equipment"] = normalize_text(str(data["equipment"]))

    # 4. Причина — СТРОГО из справочника
    if data["document_type"] == "state" and data.get("state_type") == "downtime":
        raw = data.get("reason")
        canon = find_canonical_reason(raw) if raw else None

        # Если Qwen вернула "Прочее" ИЛИ валидное значение,
        # которое НЕ подтверждается контекстом — ищем в контексте
        reason_in_context = find_canonical_reason(context_text) if context_text else None

        # Если контекст даёт конкретную причину (не "Прочее") — используем её
        if reason_in_context and reason_in_context != "Прочее":
            canon = reason_in_context
        elif not canon or canon == "Прочее":
            canon = reason_in_context or "Прочее"

        data["reason"] = canon if canon else "Прочее"
    elif data.get("reason"):
        canon = find_canonical_reason(str(data["reason"]))
        data["reason"] = canon if canon else "Прочее"

    # 5. Узел — СТРОГО из справочника (для дефекта)
    if data.get("node"):
        canon_node = find_canonical_node(str(data["node"]))
        if canon_node == "Прочее" and context_text:
            canon_node = find_canonical_node(context_text)
        data["node"] = canon_node

    return data