import streamlit as st
import json
import requests
import numpy as np
import scipy.io.wavfile as wav
from datetime import datetime
from faster_whisper import WhisperModel
import os

from documents.schemas import validate_document, FIELD_LABELS
from storage.txt_writer import save_document, preview_document
from config.equipment_dict import normalize_text, log_recognition, sanitize_qwen_output
from config.prompts import WHISPER_INITIAL_PROMPT
from config.reasons_catalog import CANONICAL_REASONS
from config.nodes_catalog import CANONICAL_NODES
from speech.tts_engine import speak

# === НАСТРОЙКИ ===
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"
WHISPER_MODEL = "base"

DEFECT_TRIGGER_REASONS = ["ремонт", "аварийная остановка"]

st.set_page_config(page_title="Industrial Voice Agent", layout="centered")
st.title("🏭 Industrial Voice Agent (Голосовой диалог)")
st.caption("Регистрация состояния • Регистрация дефекта")


@st.cache_resource
def load_whisper():
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


def transcribe_audio(audio_bytes: bytes) -> str:
    temp_path = "temp_audio.wav"
    with open(temp_path, "wb") as f:
        f.write(audio_bytes)
    
    sample_rate, audio_data = wav.read(temp_path)
    audio_float = audio_data.astype(np.float32) / 32768.0
    if audio_data.ndim > 1:
        audio_float = audio_float[:, 0]
    
    model = load_whisper()
    segments, info = model.transcribe(
        audio_float, language="ru", initial_prompt=WHISPER_INITIAL_PROMPT
    )
    return " ".join([segment.text for segment in segments])


def extract_data_with_qwen(context_text: str) -> str:
    now = datetime.now()
    record_time = now.strftime("%H:%M")
    record_date = now.strftime("%d.%m.%Y")

    prompt = f"""Ты голосовой агент производства. Извлеки данные из ДИАЛОГА (вся история важна, объединяй ответы).

ПРАВИЛА:
- document_type: ТОЛЬКО "state" или "defect".
- state_type: ТОЛЬКО "downtime", "launch", "running", "test", "maintenance".
- reason: ВЫБИРАЙ СТРОГО ИЗ СПИСКА (только для downtime):
  {", ".join(['"' + r + '"' for r in CANONICAL_REASONS])}
- node: ВЫБИРАЙ СТРОГО ИЗ СПИСКА УЗЛОВ (если есть):
  {", ".join(['"' + n + '"' for n in CANONICAL_NODES])}
  Если узел не назван или не подходит — верни null.
- НЕ придумывай данные. Если нет — null.
- Время/дата: если не названы — используй текущие ({record_date} {record_time}).

ПОЛЯ: document_type, state_type, equipment, reason, node, defect_description, date, time, operator, missing_fields, question_to_user.
question_to_user: короткий вопрос на русском для недостающих полей. Если всё есть — "".

ПРИМЕРЫ:
Вход: "Линия 2, простой, причину поставь ремонт, сломался редуктор"
Выход: {{"document_type":"state","state_type":"downtime","equipment":"Линия экструзии №2","reason":"ремонт","node":"редуктор","date":"{record_date}","time":"{record_time}","operator":null,"missing_fields":[],"question_to_user":""}}

Вход: "Токарный станок, трещина на корпусе, сломался двигатель"
Выход: {{"document_type":"defect","state_type":null,"equipment":"Токарный станок","node":"двигатель","defect_description":"трещина на корпусе","date":"{record_date}","time":"{record_time}","operator":null,"missing_fields":[],"question_to_user":""}}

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


def extract_defect_data(description: str, equipment: str, date: str, time: str) -> dict:
    now = datetime.now()
    record_time = now.strftime("%H:%M")
    record_date = now.strftime("%d.%m.%Y")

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


# === УПРАВЛЕНИЕ СОСТОЯНИЕМ ===
if "step" not in st.session_state:
    st.session_state.step = "initial"
if "dialog_context" not in st.session_state:
    st.session_state.dialog_context = ""
if "current_data" not in st.session_state:
    st.session_state.current_data = {}
if "doc_type" not in st.session_state:
    st.session_state.doc_type = "state"
if "state_saved" not in st.session_state:
    st.session_state.state_saved = False
if "defect_needed" not in st.session_state:
    st.session_state.defect_needed = False
if "defect_data" not in st.session_state:
    st.session_state.defect_data = {}


# === ШАГ 1: НАЧАЛЬНАЯ ЗАПИСЬ ===
if st.session_state.step == "initial":
    st.markdown("### 🎙️ Шаг 1: Сообщите о событии")
    st.info("""
    **Что можно зарегистрировать:**
    - 🛑 **Состояние** — простой или запуск линии
    - 🔧 **Дефект** — поломка с описанием
    
    **Автоматическое предложение:** Если причина простоя — ремонт или авария, система предложит создать документ дефекта.
    """)
    
    audio_input = st.audio_input("Запишите сообщение", key="initial_audio")
    
    if audio_input:
        if st.button("🔄 Обработать сообщение", type="primary"):
            with st.spinner("🧠 Распознаю речь и анализирую..."):
                raw_text = transcribe_audio(audio_input.getvalue())
                st.session_state.dialog_context = f"[Начальное сообщение оператора]: {raw_text}"
                
                norm_text = normalize_text(raw_text)
                log_recognition(raw_text, norm_text)
                
                raw_json = extract_data_with_qwen(st.session_state.dialog_context)
                try:
                    data = json.loads(raw_json)
                    data = sanitize_qwen_output(data, st.session_state.dialog_context)
                    st.session_state.current_data = data
                    st.session_state.doc_type = data.get("document_type", "state")
                    st.session_state.step = "clarifying"
                    st.rerun()
                except json.JSONDecodeError:
                    st.error(f"❌ Ошибка JSON от ИИ:\n{raw_json}")


# === ШАГ 2: ЦИКЛ УТОЧНЕНИЙ ===
elif st.session_state.step == "clarifying":
    st.markdown("### 🔄 Шаг 2: Уточнение данных")
    data = st.session_state.current_data
    doc_type = st.session_state.doc_type
    
    is_valid, missing, cleaned_data = validate_document(doc_type, data)
    question = data.get("question_to_user", "")

    if not is_valid:
        st.warning(f"⚠️ Не хватает данных: {', '.join(missing)}")
        
        if not question:
            missing_str = ", ".join(missing)
            question = f"Вы не указали: {missing_str}. Пожалуйста, уточните."

        st.info(f"🗣️ **Агент спрашивает:** *{question}*")
        
        with st.spinner("🔊 Генерация голоса..."):
            audio_path = speak(question)
            st.audio(audio_path, format="audio/wav", autoplay=True)

        st.markdown("---")
        st.markdown("### 🎙️ Ответьте на вопрос агента:")
        answer_audio = st.audio_input("Запишите ваш ответ", key="clarify_audio")
        
        if answer_audio:
            if st.button("✅ Отправить ответ", type="primary"):
                with st.spinner("Распознаю ваш ответ..."):
                    answer_text = transcribe_audio(answer_audio.getvalue())
                    st.success(f"Распознано: *{answer_text}*")
                    
                    st.session_state.dialog_context += f"\n[Вопрос агента]: {question}"
                    st.session_state.dialog_context += f"\n[Ответ оператора]: {answer_text}"
                    
                    with st.spinner("Агент анализирует ответ..."):
                        new_raw_json = extract_data_with_qwen(st.session_state.dialog_context)
                        try:
                            new_data = json.loads(new_raw_json)
                            new_data = sanitize_qwen_output(new_data, st.session_state.dialog_context)
                            st.session_state.current_data = new_data
                            st.session_state.doc_type = new_data.get("document_type", st.session_state.doc_type)
                            st.rerun()
                        except json.JSONDecodeError:
                            st.error(f"❌ Ошибка JSON от ИИ:\n{new_raw_json}")
    else:
        st.session_state.step = "review_state"
        st.rerun()


# === ШАГ 3: ПРЕДПРОСМОТР СОСТОЯНИЯ ===
elif st.session_state.step == "review_state":
    st.markdown("### ✅ Шаг 3: Документ состояния сформирован")
    st.success("Все обязательные поля заполнены!")
    
    doc_type = st.session_state.doc_type
    type_labels = {
        "state": "📋 Регистрация состояния",
        "defect": "🔧 Регистрация дефекта"
    }
    st.info(f"Тип документа: **{type_labels.get(doc_type, doc_type)}**")
    
    if "success_spoken" not in st.session_state:
        speak("Документ состояния сформирован. Готов к сохранению.")
        st.session_state.success_spoken = True

    _, _, final_cleaned_data = validate_document(doc_type, st.session_state.current_data)

    st.subheader("👁️ Предпросмотр документа состояния")
    preview = preview_document(doc_type, final_cleaned_data)
    st.code(preview, language="text")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Сохранить документ состояния", type="primary"):
            path = save_document(doc_type, final_cleaned_data)
            speak("Документ состояния сохранён.")
            st.success(f"✅ Документ состояния сохранён: `{path}`")
            
            st.session_state.state_saved = True
            st.session_state.state_data = final_cleaned_data
            
            if (doc_type == "state" and 
                final_cleaned_data.get("state_type") == "downtime" and
                final_cleaned_data.get("reason") in DEFECT_TRIGGER_REASONS):
                st.session_state.defect_needed = True
                st.session_state.step = "defect_prompt"
            else:
                st.session_state.step = "done"
            
            st.rerun()
            
    with col2:
        if st.button("🗑️ Отменить и начать заново"):
            for key in ["step", "dialog_context", "current_data", "doc_type", "success_spoken", "state_saved", "defect_needed", "defect_data"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()


# === ШАГ 4: ПРЕДЛОЖЕНИЕ СОЗДАТЬ ДЕФЕКТ ===
elif st.session_state.step == "defect_prompt":
    st.markdown("### 🔧 Шаг 4: Предложение зарегистрировать дефект")
    
    st.warning(f"⚠️ Причина простоя: **{st.session_state.state_data.get('reason')}**")
    st.info("Система предлагает создать дополнительный документ: **Регистрация дефекта**")
    
    defect_prompt = f"Зарегистрировать поломку для {st.session_state.state_data.get('equipment')}?"
    st.markdown(f"**Вопрос агента:** *{defect_prompt}*")
    
    with st.spinner("🔊 Генерация голоса..."):
        audio_path = speak(defect_prompt)
        st.audio(audio_path, format="audio/wav", autoplay=True)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Да, создать документ дефекта", type="primary"):
            defect_data = {
                "document_type": "defect",
                "equipment": st.session_state.state_data.get("equipment"),
                "node": st.session_state.state_data.get("node"),
                "defect_description": None,
                "date": st.session_state.state_data.get("date"),
                "time": st.session_state.state_data.get("time"),
                "operator": st.session_state.state_data.get("operator"),
            }
            st.session_state.defect_data = defect_data
            st.session_state.step = "defect_description"
            st.rerun()
    
    with col2:
        if st.button("❌ Нет, пропустить"):
            st.session_state.step = "done"
            st.rerun()


# === ШАГ 5: ОПИСАНИЕ ДЕФЕКТА ===
elif st.session_state.step == "defect_description":
    st.markdown("### 🔧 Шаг 5: Описание поломки")
    st.info("Опишите, что сломалось. Например: поломка двигателя, трещина на корпусе.")
    
    speak("Опишите, что сломалось. Например: поломка двигателя, трещина на корпусе.")
    
    defect_audio = st.audio_input("Запишите описание поломки", key="defect_audio")
    
    if defect_audio:
        if st.button("🔄 Обработать описание", type="primary"):
            with st.spinner("Распознаю описание поломки..."):
                description = transcribe_audio(defect_audio.getvalue())
                st.success(f"Распознано: *{description}*")
                
                with st.spinner("Извлекаю данные дефекта..."):
                    try:
                        defect_extracted = extract_defect_data(
                            description,
                            st.session_state.state_data.get("equipment"),
                            st.session_state.state_data.get("date"),
                            st.session_state.state_data.get("time")
                        )
                        st.session_state.defect_data.update(defect_extracted)
                        st.session_state.step = "review_defect"
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Ошибка извлечения данных: {e}")


# === ШАГ 6: ПРЕДПРОСМОТР ДЕФЕКТА ===
elif st.session_state.step == "review_defect":
    st.markdown("### ✅ Шаг 6: Документ дефекта сформирован")
    
    defect_data = st.session_state.defect_data
    is_valid, missing, cleaned_defect = validate_document("defect", defect_data)
    
    if not is_valid:
        st.warning(f"⚠️ Не хватает данных: {', '.join(missing)}")
        
        for field in missing:
            val = st.text_input(f"{field}", key=f"defect_{field}")
            if val.strip():
                cleaned_defect[field] = val
        
        if st.button("✅ Обновить данные"):
            st.session_state.defect_data = cleaned_defect
            st.rerun()
    else:
        st.success("Все поля заполнены!")
        
        st.subheader("👁️ Предпросмотр документа дефекта")
        preview = preview_document("defect", cleaned_defect)
        st.code(preview, language="text")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Сохранить документ дефекта", type="primary"):
                path = save_document("defect", cleaned_defect)
                speak("Документ дефекта сохранён.")
                st.success(f"✅ Документ дефекта сохранён: `{path}`")
                
                st.session_state.step = "done"
                st.rerun()
        
        with col2:
            if st.button("🗑️ Отменить дефект"):
                st.session_state.step = "done"
                st.rerun()


# === ШАГ 7: ЗАВЕРШЕНИЕ ===
elif st.session_state.step == "done":
    st.markdown("### 🎉 Регистрация завершена")
    st.success("Все документы обработаны!")
    
    if st.session_state.get("state_saved"):
        st.info("✅ Документ состояния сохранён")
    
    if st.session_state.get("defect_data"):
        st.info("✅ Документ дефекта сохранён")
    
    if st.button("🔄 Начать новую регистрацию"):
        for key in ["step", "dialog_context", "current_data", "doc_type", "success_spoken", "state_saved", "defect_needed", "defect_data", "state_data"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()