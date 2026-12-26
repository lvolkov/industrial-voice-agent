from config.equipment_dict import normalize_text, find_suspicious_words

tests = [
    "Запиши простой паргленционным причинам, нет персонала, линия к струзи №5.",
    "Выпуск желоба сто двадцать пять тысяч семьсот шестьдесят кг.",
    "Брак на токарной станке, трещина на трубе.",
]

for t in tests:
    print(f"RAW:  {t}")
    print(f"NORM: {normalize_text(t)}")
    print(f"Сusp: {find_suspicious_words(t)}\n")