import os
import sys
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

from core.voice_engine import VoiceEngine
import server

def test_voice_engine_defaults():
    engine = VoiceEngine()
    assert engine.tts_model == "maya", "Default TTS model in VoiceEngine should be 'maya'"
    assert engine.stt_model == "groq", "Default STT model in VoiceEngine should be 'groq'"

def test_voice_engine_model_switching():
    engine = VoiceEngine()
    engine.set_tts_model("nvidia")
    assert engine.tts_model == "nvidia", "Setting TTS model to 'nvidia' failed"
    
    engine.set_stt_model("nvidia")
    assert engine.stt_model == "nvidia", "Setting STT model to 'nvidia' failed"
    
    engine.set_tts_model("maya")
    assert engine.tts_model == "maya", "Setting TTS model back to 'maya' failed"

def test_server_default_audio_models():
    expected_tts = os.getenv("DEFAULT_TTS_MODEL", "maya").lower()
    expected_stt = os.getenv("DEFAULT_STT_MODEL", "groq").lower()
    assert server.current_tts_model == expected_tts, f"Server TTS model should match '{expected_tts}'"
    assert server.current_stt_model == expected_stt, f"Server STT model should match '{expected_stt}'"

if __name__ == "__main__":
    print("=== Testing Maya TTS Defaults and Model Selection ===")
    test_voice_engine_defaults()
    print("[OK] VoiceEngine default model test passed (TTS='maya', STT='groq')")
    test_voice_engine_model_switching()
    print("[OK] VoiceEngine model switching test passed")
    test_server_default_audio_models()
    print("[OK] Server default audio models test passed")
    print("=== All Audio Model Selection Tests Passed Successfully! ===")
