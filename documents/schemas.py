from pydantic import BaseModel, Field
from typing import Optional

# === 1. РЕГИСТРАЦИЯ СОСТОЯНИЯ (простой или запуск) ===
class StateSchema(BaseModel):
    document_type: str = "state"
    state_type: Optional[str] = None  # "downtime" или "launch"
    equipment: Optional[str] = None
    reason: Optional[str] = None  # Обязательно если state_type = "downtime"
    date: Optional[str] = None
    time: Optional[str] = None
    operator: Optional[str] = None

# === 2. РЕГИСТРАЦИЯ ДЕФЕКТА (поломка) ===
class DefectSchema(BaseModel):
    document_type: str = "defect"
    equipment: Optional[str] = None
    node: Optional[str] = None  # Узел (опционально)
    defect_description: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    operator: Optional[str] = None

# Реестр схем
SCHEMAS = {
    "state": StateSchema,
    "defect": DefectSchema,
}

# Обязательные поля для каждого типа
REQUIRED_FIELDS = {
    "state": ["state_type", "equipment", "time", "date"],  # reason проверяется отдельно
    "defect": ["equipment", "defect_description", "time", "date"],
}

# Человеческие названия полей
FIELD_LABELS = {
    "state_type": "Тип состояния",
    "equipment": "Оборудование",
    "reason": "Причина простоя",
    "date": "Дата события",
    "time": "Время события",
    "node": "Узел/деталь",
    "defect_description": "Описание дефекта",
    "operator": "ФИО оператора",
}

def get_schema(doc_type: str):
    """Вернуть Pydantic-модель по типу документа."""
    return SCHEMAS.get(doc_type)

def check_missing_fields(doc_type: str, data: dict) -> list:
    """Проверить обязательные поля."""
    if doc_type not in REQUIRED_FIELDS:
        return ["Неизвестный тип документа"]
    
    missing = []
    for field in REQUIRED_FIELDS[doc_type]:
        val = data.get(field)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            missing.append(FIELD_LABELS.get(field, field))
    
    # Специальная проверка для state: если простой, нужна причина
    if doc_type == "state" and data.get("state_type") == "downtime":
        reason = data.get("reason")
        if reason is None or (isinstance(reason, str) and reason.strip() == ""):
            if "Причина простоя" not in missing:
                missing.append("Причина простоя")
    
    return missing

def validate_document(doc_type: str, data: dict):
    """Валидация через Pydantic + проверка обязательных полей."""
    schema = get_schema(doc_type)
    if schema is None:
        return False, ["Неизвестный тип документа"], None
    
    try:
        model = schema(**data)
        cleaned = model.model_dump()
    except Exception as e:
        return False, [f"Ошибка структуры: {e}"], None
    
    missing = check_missing_fields(doc_type, cleaned)
    return len(missing) == 0, missing, cleaned