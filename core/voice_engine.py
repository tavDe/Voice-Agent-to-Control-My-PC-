import asyncio
import logging
import threading
from typing import Callable, Optional
from core.nvidia_tts import NvidiaTTS
from core.nvidia_stt import NvidiaSTT
from core.groq_stt import GroqSTT
from core.maya_tts import MayaTTS

logger = logging.getLogger("VoiceEngine")

class VoiceEngine:
    def __init__(
        self,
        stt_model: str = "groq",
        tts_model: str = "maya",
        tts_voice: str = "Zira",
        on_speech_recognized: Optional[Callable[[str], None]] = None,
        on_tts_start: Optional[Callable[[], None]] = None,
        on_tts_end: Optional[Callable[[], None]] = None,
    ):
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.tts_voice = tts_voice
        self.on_speech_recognized = on_speech_recognized
        self.on_tts_start = on_tts_start
        self.on_tts_end = on_tts_end

        self.recorder = None
        self.tts = None
        self.maya_tts = MayaTTS()
        self.nvidia_tts = NvidiaTTS()
        self.nvidia_stt = NvidiaSTT()
        self.groq_stt = GroqSTT()
        self.is_tts_playing = False
        self.listening = True
        self.processing = False

        self._has_realtimestt = False
        self._has_realtimetts = False

    def initialize_local_audio(self) -> bool:
        """Try to initialize Groq STT, NVIDIA STT/TTS, RealtimeSTT, and RealtimeTTS engines."""
        if self.groq_stt.is_configured():
            logger.info("Groq Whisper STT (whisper-large-v3-turbo) is enabled via GROQ_API_KEY.")
        if self.nvidia_tts.is_configured():
            logger.info("NVIDIA Chatterbox TTS is enabled via NVIDIA_API_KEY.")
        if self.nvidia_stt.is_configured():
            logger.info("NVIDIA Parakeet CTC 0.6B ASR STT is enabled via NVIDIA_API_KEY.")


        try:
            # pyrefly: ignore [missing-import]
            from RealtimeTTS import TextToAudioStream, SystemEngine
            engine = SystemEngine(voice=self.tts_voice)
            self.tts = TextToAudioStream(
                engine,
                on_audio_stream_start=self._handle_tts_start,
                on_audio_stream_stop=self._handle_tts_end
            )
            self._has_realtimetts = True
            logger.info("RealtimeTTS initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize RealtimeTTS: {e}")
            self._has_realtimetts = False

        try:
            # pyrefly: ignore [missing-import]
            from RealtimeSTT import AudioToTextRecorder
            self.recorder = AudioToTextRecorder(model=self.stt_model, use_microphone=True)
            self.recorder.text(self._on_text_from_mic)
            self._has_realtimestt = True
            logger.info("RealtimeSTT initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize RealtimeSTT: {e}")
            self._has_realtimestt = False

        return self.nvidia_stt.is_configured() or self._has_realtimestt

    def set_tts_model(self, model: str):
        """Set active TTS model ('maya' or 'nvidia')."""
        self.tts_model = model.lower()
        logger.info(f"VoiceEngine active TTS model set to: {self.tts_model}")

    def set_stt_model(self, model: str):
        """Set active STT model ('groq' or 'nvidia')."""
        self.stt_model = model.lower()
        logger.info(f"VoiceEngine active STT model set to: {self.stt_model}")

    def transcribe_audio_bytes(self, audio_bytes: bytes, sample_rate_hz: int = 16000, model: Optional[str] = None) -> Optional[str]:
        """Transcribe audio bytes using preferred STT model with fallback."""
        target_model = (model or self.stt_model).lower()
        if target_model == "groq" or not target_model:
            if self.groq_stt.is_configured():
                res = self.groq_stt.transcribe_bytes(audio_bytes)
                if res:
                    return res
            if self.nvidia_stt.is_configured():
                res = self.nvidia_stt.transcribe_bytes(audio_bytes, sample_rate_hz)
                if res:
                    return res
        else:
            if self.nvidia_stt.is_configured():
                res = self.nvidia_stt.transcribe_bytes(audio_bytes, sample_rate_hz)
                if res:
                    return res
            if self.groq_stt.is_configured():
                res = self.groq_stt.transcribe_bytes(audio_bytes)
                if res:
                    return res
        return None

    def transcribe_audio_file(self, filepath: str, model: Optional[str] = None) -> Optional[str]:
        """Transcribe an audio file using preferred STT model with fallback."""
        target_model = (model or self.stt_model).lower()
        if target_model == "groq" or not target_model:
            if self.groq_stt.is_configured():
                res = self.groq_stt.transcribe_file(filepath)
                if res:
                    return res
            if self.nvidia_stt.is_configured():
                res = self.nvidia_stt.transcribe_file(filepath)
                if res:
                    return res
        else:
            if self.nvidia_stt.is_configured():
                res = self.nvidia_stt.transcribe_file(filepath)
                if res:
                    return res
            if self.groq_stt.is_configured():
                res = self.groq_stt.transcribe_file(filepath)
                if res:
                    return res
        return None


    def _handle_tts_start(self):
        self.is_tts_playing = True
        self.listening = False
        logger.info("[TTS] Speaking started -> Microphone muted")
        if self.on_tts_start:
            self.on_tts_start()

    def _handle_tts_end(self):
        self.is_tts_playing = False
        self.listening = True
        logger.info("[TTS] Speaking finished -> Microphone unmuted")
        if self.on_tts_end:
            self.on_tts_end()

    def _on_text_from_mic(self, text: str):
        if not text or not text.strip():
            return
        if self.processing or not self.listening:
            logger.debug("Skipping audio input - currently processing or speaking")
            return

        logger.info(f"Microphone transcribed text: '{text}'")
        if self.on_speech_recognized:
            self.on_speech_recognized(text)

    def speak_text_sync(self, text: str, language: str = "en", description: Optional[str] = None, model: Optional[str] = None) -> Optional[bytes]:
        """Speak out text using Maya1, NVIDIA, or fallback TTS engine."""
        target_model = (model or self.tts_model).lower()
        
        if target_model == "maya" or not target_model:
            if self.maya_tts.is_configured():
                audio_bytes = self.maya_tts.synthesize(text, description=description, language=language)
                if audio_bytes:
                    logger.info("Maya1 TTS speech generated successfully.")
                    return audio_bytes

            if self.nvidia_tts.is_configured():
                audio_bytes = self.nvidia_tts.synthesize(text, language=language)
                if audio_bytes:
                    logger.info("NVIDIA TTS speech generated successfully (Maya fallback).")
                    return audio_bytes
        else:
            if self.nvidia_tts.is_configured():
                audio_bytes = self.nvidia_tts.synthesize(text, language=language)
                if audio_bytes:
                    logger.info("NVIDIA TTS speech generated successfully.")
                    return audio_bytes

            if self.maya_tts.is_configured():
                audio_bytes = self.maya_tts.synthesize(text, description=description, language=language)
                if audio_bytes:
                    logger.info("Maya1 TTS speech generated successfully (NVIDIA fallback).")
                    return audio_bytes

        if self._has_realtimetts and self.tts:
            try:
                self.tts.feed(text)
                self.tts.play()
            except Exception as e:
                logger.error(f"TTS playback error: {e}")
        else:
            logger.info(f"[TTS Fallback - Speech]: {text}")
        return None

    def speak_text_async(self, text: str, language: str = "en", description: Optional[str] = None, model: Optional[str] = None):
        """Speak out text asynchronously using Maya1, NVIDIA, or fallback TTS engine."""
        def _async_synth():
            self.speak_text_sync(text, language=language, description=description, model=model)

        threading.Thread(target=_async_synth, daemon=True).start()

    def stop(self):
        """Cleanup recorder and TTS."""
        if self.recorder:
            try:
                self.recorder.stop()
            except Exception:
                pass
