from documents.schemas import validate_document

# Тест 1: неполный простой
data = {
    "document_type": "downtime",
    "equipment": "Токарный станок №5",
    "reason": "Неисправность двигателя",
    "date": "26.12.2026",
    "start_time": "13:07",
    "end_time": None,
    "duration": None,
}
is_valid, missing, cleaned = validate_document("downtime", data)
print(f"Тест 1 (простой неполный): valid={is_valid}, missing={missing}")

# Тест 2: полный выпуск
data2 = {
    "document_type": "production",
    "line": "Линия 1",
    "product_type": "Желоб 120",
    "quantity_kg": "5760",
    "date": "26.12.2026",
    "shift_start": "08:00",
    "shift_end": "20:00",
}
is_valid2, missing2, cleaned2 = validate_document("production", data2)
print(f"Тест 2 (выпуск полный): valid={is_valid2}, missing={missing2}")

# Тест 3: брак без вида
data3 = {
    "document_type": "quality",
    "equipment": "Линия 2",
    "product_type": "Труба",
    "defect_type": None,
    "quantity_defective_kg": "120",
    "date": "26.12.2026",
}
is_valid3, missing3, cleaned3 = validate_document("quality", data3)
print(f"Тест 3 (брак без вида): valid={is_valid3}, missing={missing3}")