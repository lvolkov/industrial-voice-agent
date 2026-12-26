# main.py
import os
import sys
import json
import requests
import numpy as np
import sounddevice as sd
import subprocess
from datetime import datetime
from faster_whisper import WhisperModel

from documents.schemas import validate_document
from storage.txt_writer import save_document, preview_document
from config.equipment_dict import (
    normalize_text, log_recognition, find_suspicious_words, sanitize_qwen_output
)
from config.prompts import WHISPER_INITIAL_PROMPT
from config.reasons_catalog import CANONICAL_REASONS
from config.nodes_catalog import CANONICAL_NODES
from speech.tts_engine import speak

# === НАСТРОЙКИ ===
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"
WHISPER_MODEL = "base"
DURATION_INITIAL = 15
DURATION_ANSWER = 7

# Причины, при которых предлагаем создать документ дефекта
DEFECT_TRIGGER_REASONS = ["ремонт", "аварийная остановка"]


# === КЕШИРОВАНИЕ МОДЕЛИ WHISPER ===
_whisper_model = None


def get_whisper_model():
    """Вернуть единый экземпляр WhisperModel (загрузка только при первом запуске)."""
    global _whisper_model
    if _whisper_model is None:
        print("🧠 Загрузка модели Whisper (только при первом запуске)...")
        _whisper_model = WhisperModel(
            WHISPER_MODEL, device="cpu", compute_type="int8"
        )
    return _whisper_model


def record_audio(duration=DURATION_INITIAL):
    print(f"🎙️ Говорите в микрофон ({duration} сек)...")
    sample_rate = 16000
    audio = sd.rec(int(duration * sample_rate),
                   samplerate=sample_rate, channels=1, dtype='int16')
    sd.wait()
    print("✅ Запись завершена.")
    return (audio.astype(np.float32) / 32768.0).flatten()


def transcribe_audio(audio_array):
    print("🧠 Распознаю речь через Whisper...")
    model = get_whisper_model()
    segments, info = model.transcribe(
        audio_array, language="ru", initial_prompt=WHISPER_INITIAL_PROMPT
    )
    return " ".join([segment.text for segment in segments])


def extract_data_with_qwen(context_text: str):
    now = datetime.now()
    record_time = now.strftime("%H:%M")
    record_date = now.strftime("%d.%m.%Y")

    prompt = f"""Ты голосовой агент производства. Извлеки данные из ДИАЛОГА (вся история важна, объединяй ответы).

ПРАВИЛА:
- document_type: ТОЛЬКО "state" или "defect".
- state_type: ТОЛЬКО "downtime", "launch", "running", "test", "maintenance".
- reason: ВЫБИРАЙ СТРОГО ИЗ СПИСКА (только для downtime):
  {", ".join(['"' + r + '"' for r in CANONICAL_REASONS])}
  Если оператор сказал "причина X", "поставь причину X", "из-за X" — используй X из списка.
  Если описание поломки НЕ совпадает ни с одной причиной — верни null.
- node: ВЫБИРАЙ СТРОГО ИЗ СПИСКА УЗЛОВ (если есть):
  {", ".join(['"' + n + '"' for n in CANONICAL_NODES])}
  Если узел не назван или не подходит — верни null.
- НЕ придумывай данные. Если нет — null.
- Время/дата: если не названы — используй текущие ({record_date} {record_time}).

ПОЛЯ: document_type, state_type, equipment, reason, node, defect_description, date, time, operator, missing_fields, question_to_user.
question_to_user: короткий вопрос на русском для недостающих полей. Если всё есть — "".

ПРИМЕРЫ:
Вход: "Линия 2, простой, причину поставь ремонт, сломался редуктор"
Выход: {{"document_type":"state","state_type":"downtime","equipment":"Линия экструзии №2","reason":"ремонт","node":"Редуктор","date":"{record_date}","time":"{record_time}","operator":null,"missing_fields":[],"question_to_user":""}}

Вход: "Линия 1, простой, нет людей"
Выход: {{"document_type":"state","state_type":"downtime","equipment":"Линия экструзии №1","reason":"нет персонала","date":"{record_date}","time":"{record_time}","operator":null,"missing_fields":[],"question_to_user":""}}

Вход: "Токарный станок, трещина на корпусе, сломался двигатель"
Выход: {{"document_type":"defect","state_type":null,"equipment":"Токарный станок","node":"Двигатель главный","defect_description":"трещина на корпусе","date":"{record_date}","time":"{record_time}","operator":null,"missing_fields":[],"question_to_user":""}}

ДИАЛОГ:
{context_text}

Ответь ТОЛЬКО валидным JSON."""

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json"
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def play_audio(filepath):
    """Воспроизводит WAV файл в ОС."""
    if os.name == 'nt':
        subprocess.run(
            ['powershell', '-c', f'(New-Object Media.SoundPlayer "{filepath}").PlaySync();'],
            capture_output=True
        )
    else:
        subprocess.run(['aplay', filepath] if os.name == 'posix' else ['afplay', filepath])


def check_defect_needed(doc_type: str, data: dict) -> bool:
    """Проверить, нужно ли создать документ дефекта."""
    if doc_type != "state":
        return False
    if data.get("state_type") != "downtime":
        return False
    return data.get("reason") in DEFECT_TRIGGER_REASONS


def create_defect_from_state(state_data: dict) -> dict:
    """Создать заготовку документа дефекта на основе состояния."""
    return {
        "document_type": "defect",
        "equipment": state_data.get("equipment"),
        "node": state_data.get("node"),
        "defect_description": None,
        "date": state_data.get("date"),
        "time": state_data.get("time"),
        "operator": state_data.get("operator"),
    }


def collect_defect_description() -> str:
    """Записать голосом описание дефекта."""
    print("\n🔧 Теперь зарегистрируем поломку.")
    speak("Опишите, что сломалось. Например: поломка двигателя, трещина на корпусе.")
    audio = record_audio(duration=DURATION_ANSWER)
    text = transcribe_audio(audio)
    print(f"📝 Распознано: {text}")
    return text


def extract_defect_data(description: str, equipment: str, date: str, time: str) -> dict:
    """Извлечь данные дефекта из описания."""
    prompt = f"""Ты агент производства. Извлеки данные о поломке в JSON.

ПОЛЯ:
- equipment: "{equipment}" (не меняй)
- node: ВЫБИРАЙ СТРОГО ИЗ СПИСКА: {", ".join(['"' + n + '"' for n in CANONICAL_NODES])} (если есть, иначе null)
- defect_description: краткое описание поломки
- date: "{date}"
- time: "{time}"
- operator: null

Описание поломки: {description}

Ответь ТОЛЬКО валидным JSON."""

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json"
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return json.loads(resp.json()["message"]["content"])


def main():
    print("=== Industrial Voice Agent MVP (Voice Dialog) ===")
    print("Типы документов: Регистрация состояния, Регистрация дефекта\n")

    # 1. Первоначальная запись
    audio = record_audio(duration=DURATION_INITIAL)
    raw_text = transcribe_audio(audio)
    print(f"📝 Распознанный текст: {raw_text}")

    if not raw_text.strip():
        print("❌ Текст пуст. Попробуйте ещё раз.")
        return

    # 2. Нормализация
    text = normalize_text(raw_text)
    log_recognition(raw_text, text)

    if text != raw_text:
        print(f"🔧 После нормализации: {text}")

    suspicious = find_suspicious_words(raw_text)
    if suspicious:
        print(f"⚠️ Подозрительные слова: {suspicious}")

    # 3. Инициализация контекста
    dialog_context = f"[Начальное сообщение оператора]: {text}"

    max_retries = 3
    retry_count = 0
    is_valid = False
    cleaned_data = {}
    doc_type = "state"

    # 4. Цикл голосового уточнения
    while not is_valid and retry_count < max_retries:
        print("\n🤖 Отправляю данные в Qwen для анализа...")
        raw_json = extract_data_with_qwen(dialog_context)

        try:
            data = json.loads(raw_json)
            data = sanitize_qwen_output(data, dialog_context)
        except json.JSONDecodeError:
            print(f"❌ Qwen вернула невалидный JSON:\n{raw_json}")
            return

        doc_type = data.get("document_type", "state")
        is_valid, missing, cleaned_data = validate_document(doc_type, data)

        if not is_valid:
            retry_count += 1
            question = data.get("question_to_user", "")

            if not question:
                missing_str = ", ".join(missing)
                question = f"Вы не указали: {missing_str}. Пожалуйста, уточните."

            print(f"\n⚠️ Не хватает данных: {missing}")
            print(f"🗣️ Агент задаёт вопрос: \"{question}\"")

            audio_path = speak(question)
            play_audio(audio_path)

            print(f"🎙️ Говорите ответ ({DURATION_ANSWER} сек, или скажите 'отмена'):")
            answer_audio = record_audio(duration=DURATION_ANSWER)
            answer_text = transcribe_audio(answer_audio)
            print(f"📝 Распознанный ответ: {answer_text}")

            if "отмена" in answer_text.lower() or "хватит" in answer_text.lower():
                print("🗑️ Регистрация документа отменена пользователем.")
                return

            dialog_context += f"\n[Уточняющий вопрос агента]: {question}"
            dialog_context += f"\n[Ответ оператора]: {answer_text}"

        else:
            break

    if not is_valid:
        print("❌ Не удалось собрать все данные после нескольких попыток. Документ отменён.")
        return

    # 5. Предпросмотр и сохранение состояния
    print("\n" + "=" * 50)
    print("ДОКУМЕНТ 1: РЕГИСТРАЦИЯ СОСТОЯНИЯ")
    print("=" * 50)
    print(preview_document(doc_type, cleaned_data))
    print("=" * 50)

    success_msg = "Документ состояния сформирован. Сохранить?"
    speak(success_msg)
    play_audio(speak(success_msg))

    save_choice = input("\n💾 Сохранить документ состояния? (Enter = да, 'отмена' = нет): ").lower()
    if save_choice != 'отмена':
        state_path = save_document(doc_type, cleaned_data)
        final_msg = "Документ состояния сохранён."
        speak(final_msg)
        play_audio(speak(final_msg))
        print(f"✅ Документ состояния сохранён: {state_path}")
    else:
        print("🗑️ Документ состояния отменён.")
        return

    # 6. Проверка необходимости дефекта
    if check_defect_needed(doc_type, cleaned_data):
        print("\n" + "=" * 50)
        print("⚠️ Причина простоя связана с поломкой.")
        print("Предлагаю зарегистрировать документ: РЕГИСТРАЦИЯ ДЕФЕКТА")
        print("=" * 50)

        defect_prompt = f"Зарегистрировать поломку для {cleaned_data.get('equipment')}?"
        speak(defect_prompt)
        play_audio(speak(defect_prompt))

        defect_choice = input("\n🔧 Создать документ дефекта? (Enter = да, 'нет' = пропустить): ").lower()

        if defect_choice != 'нет':
            # Создаём заготовку дефекта
            defect_data = create_defect_from_state(cleaned_data)

            # Запрашиваем описание дефекта
            description = collect_defect_description()

            # Извлекаем данные дефекта
            try:
                defect_extracted = extract_defect_data(
                    description,
                    cleaned_data.get("equipment"),
                    cleaned_data.get("date"),
                    cleaned_data.get("time")
                )
                defect_data.update(defect_extracted)
            except Exception as e:
                print(f"⚠️ Ошибка извлечения данных дефекта: {e}")
                print("Используем данные по умолчанию.")

            # Валидация дефекта
            is_defect_valid, defect_missing, defect_cleaned = validate_document("defect", defect_data)

            if not is_defect_valid:
                print(f"⚠️ Не хватает данных для дефекта: {defect_missing}")
                for field in defect_missing:
                    val = input(f"  - {field}: ")
                    if val.strip():
                        defect_cleaned[field] = val

            # Предпросмотр дефекта
            print("\n" + "=" * 50)
            print("ДОКУМЕНТ 2: РЕГИСТРАЦИЯ ДЕФЕКТА")
            print("=" * 50)
            print(preview_document("defect", defect_cleaned))
            print("=" * 50)

            defect_save = input("\n💾 Сохранить документ дефекта? (Enter = да, 'нет' = отмена): ").lower()
            if defect_save != 'нет':
                defect_path = save_document("defect", defect_cleaned)
                speak("Документ дефекта сохранён.")
                play_audio(speak("Документ дефекта сохранён."))
                print(f"✅ Документ дефекта сохранён: {defect_path}")
            else:
                print("🗑️ Документ дефекта отменён.")
    else:
        print("\n✅ Регистрация завершена. Документ дефекта не требуется.")

    print("\n🎉 Все документы обработаны.")


if __name__ == "__main__":
    main()