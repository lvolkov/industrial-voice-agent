import sounddevice as sd
import numpy as np
from datetime import datetime
from faster_whisper import WhisperModel
import os

# === НАСТРОЙКИ ===
SAMPLE_RATE = 16000
WHISPER_MODEL = "base"
OUTPUT_DIR = "voice_notes"

def record_audio():
    """Запись аудио до нажатия Enter."""
    print("🎙️ Нажмите Enter для начала записи...")
    input()
    
    print("🔴 Идёт запись... Говорите. Нажмите Enter для остановки.")
    buffer = []
    
    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        buffer.append(indata.copy())
    
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16', callback=callback):
        input()
    
    audio = np.concatenate(buffer).flatten()
    duration = len(audio) / SAMPLE_RATE
    print(f"✅ Запись завершена. Длительность: {duration:.1f} сек")
    
    return audio

def transcribe_audio(audio):
    """Транскрипция аудио в текст (без промпта — свободный режим)."""
    print("🧠 Распознаю речь через Whisper...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        audio.astype(np.float32) / 32768.0, 
        language="ru"
    )
    text = " ".join([segment.text for segment in segments])
    return text

def save_to_file(text: str) -> str:
    """Сохранить текст в файл с датой/временем."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    now = datetime.now()
    filename = f"note_{now.strftime('%Y-%m-%d_%H%M%S')}.txt"
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    content = f"Голосовая заметка\nДата: {now.strftime('%d.%m.%Y %H:%M:%S')}\n\n{text}\n"
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    
    return filepath

def main():
    print("=== Голосовые заметки ===\n")
    
    # 1. Запись
    audio = record_audio()
    
    # 2. Транскрипция
    text = transcribe_audio(audio)
    print(f"\n📝 Распознанный текст:\n{text}\n")
    
    # 3. Сохранение
    filepath = save_to_file(text)
    print(f"💾 Сохранено в: {filepath}")
    
    # 4. Копирование в буфер обмена
    try:
        import pyperclip
        pyperclip.copy(text)
        print("📋 Текст скопирован в буфер обмена")
    except ImportError:
        print("⚠️ pyperclip не установлен. Установите: pip install pyperclip")

if __name__ == "__main__":
    main()