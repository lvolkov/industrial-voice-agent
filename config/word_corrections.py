# config/word_corrections.py
import re
import pymorphy3
from config.equipment_catalog import EQUIPMENT_ALIASES
from config.reasons_catalog import REASONS_ALIASES, STATES_ALIASES

# Инициализируем анализатор
morph = pymorphy3.MorphAnalyzer()

# Справочник специфических искажений Whisper (то, что pymorphy3 не поймет)
WHISPER_HALLUCINATIONS = {
    "вот от сток": "водосток",
    "вот от стока": "водосток",
    "линья": "линия",
    "линиия": "линия",
    "екструзии": "экструзии",
    "экстружии": "экструзии",
    "паргленционным": "организационным",
    "проcтой": "простой",
    "за пуcк": "запуск",
    "не справность": "неисправность",
    "поламка": "поломка",
    "трещена": "трещина",
}

# Собираем все известные слова из справочников
KNOWN_WORDS = set()
for aliases in [EQUIPMENT_ALIASES, REASONS_ALIASES, STATES_ALIASES]:
    for canonical, variants in aliases.items():
        for word in canonical.split():
            KNOWN_WORDS.add(word.lower())
        for variant in variants:
            for word in variant.split():
                KNOWN_WORDS.add(word.lower())

def apply_word_corrections(text: str) -> str:
    """1. Исправляет специфические искажения Whisper.
       2. Приводит к начальной форме только слова, которых нет в справочнике."""
    
    # Шаг 1: Замена жестких искажений (сначала длинные фразы)
    result = text
    sorted_corrections = sorted(WHISPER_HALLUCINATIONS.items(), key=lambda x: len(x[0]), reverse=True)
    for wrong, correct in sorted_corrections:
        pattern = r'\b' + re.escape(wrong) + r'\b'
        result = re.sub(pattern, correct, result, flags=re.IGNORECASE)

    # Шаг 2: Морфологическая нормализация только для неизвестных слов
    def normalize_word(match):
        word = match.group(0)
        # Если слово есть в справочнике — не трогаем его
        if word.lower() in KNOWN_WORDS:
            return word
        # Иначе приводим к начальной форме
        p = morph.parse(word.lower())[0]
        return p.normal_form

    # Применяем только к русским словам длиной > 2 букв
    result = re.sub(r'[а-яё]+', normalize_word, result, flags=re.IGNORECASE)
    
    return result