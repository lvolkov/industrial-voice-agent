import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np
import threading
import sys

SAMPLE_RATE = 16000
OUTPUT = "voice_input.wav"

print(f"🎙️ Говорите в микрофон. Нажмите ENTER, чтобы остановить запись.")
print(f"   Файл сохранится как: {OUTPUT}\n")

buffer = []
recording = True

def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    buffer.append(indata.copy())

with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16', callback=callback):
    input()  # ждём нажатия Enter

audio = np.concatenate(buffer)
# Убираем тишину в начале/конце
audio = audio.flatten()
wav.write(OUTPUT, SAMPLE_RATE, audio)
print(f"✅ Записано {len(audio)/SAMPLE_RATE:.1f} сек → {OUTPUT}")