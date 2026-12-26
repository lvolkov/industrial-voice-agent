# speech/tts_engine.py
import torch
import soundfile as sf
import os

# Глобальная переменная для кеширования модели (чтобы не грузить её при каждом запросе)
_tts_model = None

def get_tts_model():
    global _tts_model
    if _tts_model is None:
        print("🧠 Загрузка модели Silero TTS (это займет немного времени при первом запуске)...")
        device = torch.device('cpu')
        torch.set_num_threads(4) # Оптимизация для CPU
        _tts_model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-models',
            model='silero_tts',
            language='ru', 
            speaker='v4_ru'
        )
        _tts_model.to(device)
    return _tts_model

def speak(text: str, filename: str = "agent_voice.wav") -> str:
    """Озвучивает текст и сохраняет в WAV."""
    model = get_tts_model()
    # speaker='aidar' или 'baya', 'kseniya', 'xenia'
    audio = model.apply_tts(text=text, speaker='xenia', sample_rate=48000)
    sf.write(filename, audio.numpy(), 48000)
    return filename