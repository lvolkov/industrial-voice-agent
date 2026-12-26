import sounddevice as sd
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np
from faster_whisper import WhisperModel

DURATION = 6
SAMPLE_RATE = 16000
FILENAME = "test_audio.wav"

print(f"Говорите в микрофон {DURATION} секунд...")
print("Фраза: Зафиксируй простой токарного станка номер пять. Причина — неисправность двигателя.")

# 1. Запись
audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
sd.wait()
print("Запись завершена.")

# 2. Сохранение (для отладки)
wav.write(FILENAME, SAMPLE_RATE, audio)

# 3. Конвертация int16 -> float32 [-1, 1] (mono)
audio_float = audio.astype(np.float32) / 32768.0
audio_float = audio_float.flatten()

# 4. Распознавание (передаём массив, а не файл -> av не трогаем)
print("Загружаю модель Whisper...")
model = WhisperModel("base", device="cpu", compute_type="int8")

print("Распознаю речь...")
segments, info = model.transcribe(audio_float, language="ru")

print(f"Язык: {info.language} (точность {info.language_probability:.2f})\n")
text = ""
for segment in segments:
    text += segment.text + " "
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

print(f"\nИтоговый текст: {text.strip()}")