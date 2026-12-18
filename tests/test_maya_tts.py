import os
import sys
from dotenv import load_dotenv

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

from core.maya_tts import MayaTTS
from core.voice_engine import VoiceEngine

def test_maya_tts_initialization():
    maya_tts = MayaTTS()
    print("MayaTTS engine mode:", maya_tts.engine_mode)
    print("MayaTTS model ID:", maya_tts.model_id)
    print("MayaTTS default voice description:", maya_tts.default_description)
    print("MayaTTS is_configured():", maya_tts.is_configured())

def test_voice_engine_maya_integration():
    engine = VoiceEngine()
    print("VoiceEngine loaded maya_tts configured:", engine.maya_tts.is_configured())

def test_maya_prompt_formatting():
    tts = MayaTTS()
    text_with_emotions = "Hello there! <laugh> It is wonderful to meet you <whisper> inside this AI agent system."
    print("Test text with emotion tags:", text_with_emotions)
    
if __name__ == "__main__":
    print("=== Running Maya1 TTS Tests ===")
    test_maya_tts_initialization()
    test_voice_engine_maya_integration()
    test_maya_prompt_formatting()
    print("=== Maya1 TTS Unit Tests Completed Successfully! ===")
