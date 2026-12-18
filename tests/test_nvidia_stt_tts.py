import os
import sys
import wave
import io
from dotenv import load_dotenv

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

from core.nvidia_stt import NvidiaSTT
from core.nvidia_tts import NvidiaTTS
from core.voice_engine import VoiceEngine

def test_nvidia_stt_initialization():
    stt = NvidiaSTT()
    print("NvidiaSTT configured:", stt.is_configured())
    print("STT Model:", stt.model_name)
    print("STT Function ID:", stt.function_id)
    assert stt.is_configured() == True, "NvidiaSTT should be configured with API key in .env"

def test_nvidia_tts_initialization():
    tts = NvidiaTTS()
    print("NvidiaTTS configured:", tts.is_configured())
    print("TTS Model:", tts.model_name)
    assert tts.is_configured() == True, "NvidiaTTS should be configured with API key in .env"

def test_voice_engine_integration():
    engine = VoiceEngine()
    print("VoiceEngine nvidia_stt configured:", engine.nvidia_stt.is_configured())
    print("VoiceEngine nvidia_tts configured:", engine.nvidia_tts.is_configured())
    assert engine.nvidia_stt.is_configured() == True
    assert engine.nvidia_tts.is_configured() == True

def test_stt_transcription_with_sample_wav():
    stt = NvidiaSTT()
    # Generate 1-second silent 16kHz mono WAV bytes
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b'\x00\x00' * 16000)
    wav_bytes = buf.getvalue()
    
    # Test transcribe_bytes
    result = stt.transcribe_bytes(wav_bytes)
    print("Transcribe silent WAV bytes result:", repr(result))

if __name__ == "__main__":
    print("=== Running NVIDIA STT & TTS Tests ===")
    test_nvidia_stt_initialization()
    test_nvidia_tts_initialization()
    test_voice_engine_integration()
    test_stt_transcription_with_sample_wav()
    print("=== All Tests Completed Successfully! ===")
