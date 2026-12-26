from storage.txt_writer import save_document, preview_document

# Тест 1: простой
data1 = {
    "date": "26.12.2026",
    "equipment": "Токарный станок №5",
    "reason": "Неисправность двигателя",
    "start_time": "13:07",
    "end_time": "—",
    "duration": "—",
}
path1 = save_document("downtime", data1)
print(f"Сохранено: {path1}")
print("\n=== Предпросмотр ===")
print(preview_document("downtime", data1))

# Тест 2: выпуск
data2 = {
    "date": "26.12.2026",
    "line": "Линия 1",
    "product_type": "Желоб 120",
    "quantity_kg": "5760",
    "shift_start": "08:00",
    "shift_end": "20:00",
    "operator": "Иванов И.И.",
}
path2 = save_document("production", data2)
print(f"\nСохранено: {path2}")